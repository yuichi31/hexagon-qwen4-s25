package org.hexagonqwen4.hexa.engine

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.PowerManager
import android.os.SystemClock
import androidx.compose.runtime.Immutable
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import org.hexagonqwen4.hexa.EngineService
import org.hexagonqwen4.hexa.data.ChatRequest
import org.hexagonqwen4.hexa.data.EngineStatus
import org.hexagonqwen4.hexa.data.HexaHttp
import org.hexagonqwen4.hexa.data.IdleKill
import org.hexagonqwen4.hexa.data.Prefs
import org.hexagonqwen4.hexa.data.RewindResult
import org.hexagonqwen4.hexa.data.StreamEvent
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * The UI's whole view of the engine. Five operations, everything else is internal plumbing.
 */
interface HexaBackendClient {
    fun observeStatus(): Flow<EngineUi>
    suspend fun startEngine(sessionId: String?): Boolean
    suspend fun killEngine()
    fun streamChat(req: ChatRequest): Flow<StreamEvent>
    suspend fun rewind(sessionId: String): RewindResult
}

enum class EnginePhase {
    /** Nothing is answering on 127.0.0.1:8765. */
    Stopped,
    /** Server is up, model weights are not in RAM. */
    Off,
    /** Model is loading (Start pressed, or a message woke it). */
    Waking,
    /** Model is in RAM and idle. */
    Warm,
    /** This app is streaming a reply. */
    Generating,
    /** Someone else (the laptop over adb forward / OpenAI endpoint) is using the engine. */
    Serving,
}

@Immutable
data class Links(val usb: Boolean = false, val adb: Boolean = false, val wifi: Boolean = false, val bluetooth: Boolean = false) {
    /** Best guess at how a laptop is reaching the engine. */
    val likelyBridge: String
        get() = when {
            adb || usb -> "USB"
            wifi -> "Wi-Fi"
            bluetooth -> "Bluetooth"
            else -> "Laptop"
        }
}

@Immutable
data class EngineUi(
    val phase: EnginePhase = EnginePhase.Stopped,
    val status: EngineStatus = EngineStatus.Offline,
    /** RAM held by the in-app engine process (VmRSS). 0 when a CLI daemon serves instead. */
    val residentMb: Long = 0,
    /** True when the engine runs inside this app (not a separate CLI daemon). */
    val embedded: Boolean = true,
    val liveTokS: Double = 0.0,
    val idleSinceMs: Long = 0,
    val links: Links = Links(),
    /** Why the in-app engine couldn't start, when it couldn't. */
    val error: String? = null,
    val device: DeviceHealth = DeviceHealth(),
)

/** Phone heat and battery: long local inference heats the SoC and drains the battery. */
@Immutable
data class DeviceHealth(
    /** PowerManager.THERMAL_STATUS_* (0 none … 6 shutdown). */
    val thermal: Int = 0,
    val batteryPct: Int = -1,
    val charging: Boolean = false,
) {
    val hot: Boolean get() = thermal >= 3 // SEVERE: the system is throttling hard
    val warm: Boolean get() = thermal == 2 // MODERATE
    val label: String
        get() = when (thermal) {
            0, 1 -> "Cool"
            2 -> "Warm"
            3 -> "Hot, slowing down"
            else -> "Very hot, throttled"
        }
}

class EngineController(
    private val app: Context,
    val http: HexaHttp,
    private val prefs: Prefs,
) : HexaBackendClient {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val _ui = MutableStateFlow(EngineUi())
    val ui: StateFlow<EngineUi> = _ui.asStateFlow()

    @Volatile var uiVisible: Boolean = false
        set(value) { field = value; if (value) pollNow() }

    @Volatile private var lastStatus = EngineStatus.Offline
    private val warming = AtomicBoolean(false)
    private val localGen = AtomicBoolean(false)
    private val streamLoading = AtomicBoolean(false)
    private val localOps = AtomicInteger(0)
    @Volatile private var lastLocalOpEndMs = 0L
    @Volatile private var lastActivityMs = SystemClock.elapsedRealtime()
    @Volatile private var liveTokS = 0.0
    @Volatile private var links = Links()
    @Volatile private var health = DeviceHealth()
    @Volatile private var lastNotif = ""
    private val wake = Channel<Unit>(Channel.CONFLATED)

    init {
        scope.launch { pollLoop() }
    }

    // ---------------------------------------------------------------- HexaBackendClient

    override fun observeStatus(): Flow<EngineUi> = ui

    override suspend fun startEngine(sessionId: String?): Boolean {
        if (!warming.compareAndSet(false, true)) return false
        publish()
        localOps.incrementAndGet()
        try {
            if (!ensureServer()) return false
            if (lastStatus.loaded) return true
            http.loadState(sessionId?.takeIf { it.isNotBlank() } ?: "warmup")
            return true
        } finally {
            localOps.decrementAndGet()
            lastLocalOpEndMs = SystemClock.elapsedRealtime()
            lastActivityMs = lastLocalOpEndMs
            warming.set(false)
            refreshNow()
        }
    }

    private val killing = AtomicBoolean(false)

    override suspend fun killEngine() {
        if (!killing.compareAndSet(false, true)) return
        localOps.incrementAndGet()
        try {
            if (lastStatus.busy || localGen.get()) http.stop()
            http.unload()
        } finally {
            killing.set(false)
            localOps.decrementAndGet()
            lastLocalOpEndMs = SystemClock.elapsedRealtime()
            refreshNow()
        }
    }

    override fun streamChat(req: ChatRequest): Flow<StreamEvent> = http.streamChat(req)

    override suspend fun rewind(sessionId: String): RewindResult = localOp { http.rewind(sessionId) }

    // ---------------------------------------------------------------- used by the chat layer

    /** Make sure something answers on :8765, starting the in-app engine service if needed. */
    suspend fun ensureServer(timeoutMs: Long = 20_000): Boolean {
        if (lastStatus.reachable) return true
        var st = http.status(1500)
        if (st.reachable) { lastStatus = st; return true }
        startService()
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (SystemClock.elapsedRealtime() < deadline) {
            delay(400)
            st = http.status(1500)
            if (st.reachable) { lastStatus = st; publish(); return true }
        }
        return false
    }

    fun startService() {
        try {
            ContextCompat.startForegroundService(app, Intent(app, EngineService::class.java))
        } catch (_: Throwable) {
            // Background start restrictions: the activity will start it on next launch.
        }
    }

    fun beginLocalTurn() {
        localGen.set(true)
        streamLoading.set(false)
        liveTokS = 0.0
        lastActivityMs = SystemClock.elapsedRealtime()
        publish()
        pollNow()
    }

    fun endLocalTurn() {
        localGen.set(false)
        streamLoading.set(false)
        liveTokS = 0.0
        lastLocalOpEndMs = SystemClock.elapsedRealtime()
        lastActivityMs = lastLocalOpEndMs
        publish()
        pollNow()
    }

    fun setStreamLoading(loading: Boolean) {
        if (streamLoading.getAndSet(loading) != loading) publish()
    }

    fun setLiveTokS(v: Double) {
        liveTokS = v
        publish()
    }

    /** Wraps short engine calls the app makes itself, so they are not mistaken for laptop traffic. */
    suspend fun <T> localOp(block: suspend () -> T): T {
        localOps.incrementAndGet()
        try {
            return block()
        } finally {
            localOps.decrementAndGet()
            lastLocalOpEndMs = SystemClock.elapsedRealtime()
        }
    }

    fun onScreenOff() {
        if (prefs.idleKill.value != IdleKill.ScreenOff) return
        if (localGen.get() || warming.get()) return
        val st = lastStatus
        if (st.loaded && !st.busy) scope.launch { killEngine() }
    }

    fun startAsync(sessionId: String? = null) { scope.launch { startEngine(sessionId) } }
    fun killAsync() { scope.launch { killEngine() } }

    fun pollNow() { wake.trySend(Unit) }

    suspend fun refreshNow(): EngineStatus {
        val st = http.status()
        lastStatus = st
        publish()
        return st
    }

    // ---------------------------------------------------------------- internals

    private suspend fun pollLoop() {
        while (true) {
            // While a load is in flight the engine holds its state lock; status calls would just queue up.
            if (!warming.get() && !streamLoading.get()) lastStatus = http.status()
            if (uiVisible) links = readLinks()
            if (uiVisible || localGen.get()) health = readHealth()
            publish()
            checkIdle()
            val interval = when {
                warming.get() || localGen.get() || lastStatus.loading -> 900L
                uiVisible -> 1500L
                lastStatus.loaded -> 6000L
                else -> 15000L
            }
            withTimeoutOrNull(interval) { wake.receive() }
        }
    }

    private fun derivePhase(st: EngineStatus, now: Long): EnginePhase = when {
        localGen.get() && streamLoading.get() -> EnginePhase.Waking
        localGen.get() -> EnginePhase.Generating
        warming.get() -> EnginePhase.Waking
        !st.reachable -> EnginePhase.Stopped
        st.loading -> EnginePhase.Waking
        st.busy && localOps.get() == 0 && now - lastLocalOpEndMs > 2500 -> EnginePhase.Serving
        st.loaded -> EnginePhase.Warm
        else -> EnginePhase.Off
    }

    @Synchronized
    private fun publish() {
        val now = SystemClock.elapsedRealtime()
        val st = lastStatus
        val phase = derivePhase(st, now)
        if (phase == EnginePhase.Serving || phase == EnginePhase.Generating) lastActivityMs = now
        val embedded = EngineService.isEmbeddedServerRunning() || !EngineService.isExternalDaemonDetected()
        val rss = if (embedded && st.loaded) cachedResidentMb(now) else 0L
        val next = EngineUi(
            phase = phase,
            status = st,
            residentMb = rss,
            embedded = embedded,
            liveTokS = liveTokS,
            idleSinceMs = lastActivityMs,
            links = links,
            error = if (phase == EnginePhase.Stopped) EngineService.getLastError() else null,
            device = health,
        )
        if (next != _ui.value) _ui.value = next
        updateNotification(next)
    }

    private fun checkIdle() {
        val ui = _ui.value
        if (ui.phase != EnginePhase.Warm) return
        val minutes = prefs.idleKill.value.minutes
        if (minutes <= 0) return
        val idleMs = SystemClock.elapsedRealtime() - lastActivityMs
        if (idleMs >= minutes * 60_000L) scope.launch { killEngine() }
    }

    private fun updateNotification(ui: EngineUi) {
        val text = EngineNotifications.describe(ui, SystemClock.elapsedRealtime())
        val key = "${ui.phase}|$text"
        if (key == lastNotif) return
        lastNotif = key
        EngineNotifications.update(app, ui, text)
    }

    @Volatile private var rssCache = 0L
    @Volatile private var rssAtMs = 0L

    private fun cachedResidentMb(now: Long): Long {
        if (now - rssAtMs > 2000) { rssCache = readResidentMb(); rssAtMs = now }
        return rssCache
    }

    private fun readResidentMb(): Long = try {
        File("/proc/self/status").useLines { lines ->
            lines.firstOrNull { it.startsWith("VmRSS:") }
                ?.filter { it.isDigit() }?.toLongOrNull()?.div(1024) ?: 0L
        }
    } catch (_: Exception) { 0L }

    private fun readHealth(): DeviceHealth = try {
        val pm = app.getSystemService(PowerManager::class.java)
        val bat: Intent? = ContextCompat.registerReceiver(app, null, IntentFilter(Intent.ACTION_BATTERY_CHANGED), ContextCompat.RECEIVER_EXPORTED)
        val level = bat?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = bat?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val plugged = (bat?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
        DeviceHealth(
            thermal = pm?.currentThermalStatus ?: 0,
            batteryPct = if (level >= 0 && scale > 0) level * 100 / scale else -1,
            charging = plugged,
        )
    } catch (_: Exception) { health }

    private fun readLinks(): Links {
        var usb = false
        var adb = false
        try {
            val sticky: Intent? = ContextCompat.registerReceiver(
                app, null, IntentFilter("android.hardware.usb.action.USB_STATE"), ContextCompat.RECEIVER_EXPORTED,
            )
            usb = sticky?.getBooleanExtra("connected", false) == true
            adb = usb && sticky?.getBooleanExtra("adb", false) == true
        } catch (_: Exception) { }
        var wifi = false
        var bt = false
        try {
            val cm = app.getSystemService(ConnectivityManager::class.java)
            @Suppress("DEPRECATION")
            for (n in cm.allNetworks) {
                val caps = cm.getNetworkCapabilities(n) ?: continue
                if (caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)) wifi = true
                if (caps.hasTransport(NetworkCapabilities.TRANSPORT_BLUETOOTH)) bt = true
            }
        } catch (_: Exception) { }
        return Links(usb = usb, adb = adb, wifi = wifi, bluetooth = bt)
    }
}
