package org.hexagonqwen4.hexa

import android.app.PendingIntent
import android.content.Intent
import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.hexagonqwen4.hexa.engine.EnginePhase
import org.hexagonqwen4.hexa.engine.EngineUi
import org.hexagonqwen4.hexa.engine.EngineNotifications

/** Quick Settings tile: start or kill the model from the notification shade. */
class EngineTileService : TileService() {
    private var scope: CoroutineScope? = null
    private var watch: Job? = null

    override fun onStartListening() {
        super.onStartListening()
        val s = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        scope = s
        val engine = HexaApp.get(this).engine
        engine.pollNow()
        watch = s.launch { engine.ui.collect { render(it) } }
    }

    override fun onStopListening() {
        scope?.cancel()
        scope = null
        super.onStopListening()
    }

    override fun onClick() {
        super.onClick()
        val engine = HexaApp.get(this).engine
        val ui = engine.ui.value
        when (ui.phase) {
            EnginePhase.Warm, EnginePhase.Generating, EnginePhase.Serving, EnginePhase.Waking -> engine.killAsync()
            EnginePhase.Off -> engine.startAsync(null)
            // Nothing is listening yet: the engine service must be started from the foreground app.
            EnginePhase.Stopped -> openApp()
        }
    }

    private fun openApp() {
        val i = Intent(this, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            .putExtra(MainActivity.EXTRA_START_MODEL, true)
        if (Build.VERSION.SDK_INT >= 34) {
            val pi = PendingIntent.getActivity(this, 7, i, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
            startActivityAndCollapse(pi)
        } else {
            @Suppress("DEPRECATION", "StartActivityAndCollapseDeprecated")
            startActivityAndCollapse(i)
        }
    }

    private fun render(ui: EngineUi) {
        val tile = qsTile ?: return
        tile.label = "Qwen4"
        tile.state = when (ui.phase) {
            EnginePhase.Warm, EnginePhase.Generating, EnginePhase.Serving, EnginePhase.Waking -> Tile.STATE_ACTIVE
            else -> Tile.STATE_INACTIVE
        }
        tile.subtitle = when (ui.phase) {
            EnginePhase.Stopped -> "Tap to open"
            EnginePhase.Off -> "Off"
            EnginePhase.Waking -> "Loading…"
            EnginePhase.Warm -> if (ui.residentMb > 0) EngineNotifications.formatGb(ui.residentMb) else "Loaded"
            EnginePhase.Generating -> "Writing"
            EnginePhase.Serving -> "Laptop"
        }
        tile.updateTile()
    }
}
