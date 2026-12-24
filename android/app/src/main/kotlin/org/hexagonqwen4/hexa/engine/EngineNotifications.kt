package org.hexagonqwen4.hexa.engine

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.SystemClock
import org.hexagonqwen4.hexa.EngineService
import org.hexagonqwen4.hexa.MainActivity
import org.hexagonqwen4.hexa.R

/** The persistent engine notification: what state the model is in, and one button to kill or start it. */
object EngineNotifications {
    const val CHANNEL_ID = "hexa_engine"
    const val NOTIF_ID = 1001
    const val ACTION_KILL = "org.hexagonqwen4.hexa.action.KILL_MODEL"
    const val ACTION_START = "org.hexagonqwen4.hexa.action.START_MODEL"

    @JvmStatic
    fun ensureChannel(ctx: Context) {
        val nm = ctx.getSystemService(NotificationManager::class.java) ?: return
        val ch = NotificationChannel(CHANNEL_ID, "Model status", NotificationManager.IMPORTANCE_LOW).apply {
            description = "Shows whether Qwen4 is loaded, with a button to kill it."
            setShowBadge(false)
            setSound(null, null)
        }
        nm.createNotificationChannel(ch)
    }

    /** First notification the service posts before the controller has any status. */
    @JvmStatic
    fun initial(ctx: Context): Notification = build(ctx, "Hexa", "Starting the local engine", null)

    fun describe(ui: EngineUi, now: Long = SystemClock.elapsedRealtime()): String = when (ui.phase) {
        EnginePhase.Stopped -> "Engine stopped"
        EnginePhase.Off -> "Model off"
        EnginePhase.Waking -> "Loading Qwen4…"
        EnginePhase.Generating -> "Writing a reply"
        EnginePhase.Serving -> "Serving a laptop request"
        EnginePhase.Warm -> {
            val idleMin = ((now - ui.idleSinceMs) / 60_000L).coerceAtLeast(0)
            val mem = if (ui.residentMb > 0) " · ${formatGb(ui.residentMb)}" else ""
            if (idleMin < 1) "Qwen4 loaded$mem" else "Qwen4 loaded$mem · idle ${idleMin}m"
        }
    }

    fun update(ctx: Context, ui: EngineUi, text: String) {
        if (!EngineService.isRunning()) return
        if (ctx.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) return
        val action = when (ui.phase) {
            EnginePhase.Warm, EnginePhase.Generating, EnginePhase.Waking, EnginePhase.Serving ->
                Notification.Action.Builder(null, "Kill model", servicePI(ctx, ACTION_KILL)).build()
            EnginePhase.Off -> Notification.Action.Builder(null, "Start model", servicePI(ctx, ACTION_START)).build()
            EnginePhase.Stopped -> null
        }
        val nm = ctx.getSystemService(NotificationManager::class.java) ?: return
        nm.notify(NOTIF_ID, build(ctx, "Hexa", text, action))
    }

    private fun build(ctx: Context, title: String, text: String, action: Notification.Action?): Notification {
        val open = Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP)
        val pi = PendingIntent.getActivity(ctx, 0, open, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val b = Notification.Builder(ctx, CHANNEL_ID)
            .setContentTitle(title)
            .setContentText(text)
            .setSmallIcon(R.drawable.ic_tile_hexa)
            .setContentIntent(pi)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setShowWhen(false)
            .setCategory(Notification.CATEGORY_SERVICE)
        if (action != null) b.addAction(action)
        return b.build()
    }

    private fun servicePI(ctx: Context, action: String): PendingIntent {
        val i = Intent(ctx, EngineService::class.java).setAction(action)
        return PendingIntent.getService(ctx, action.hashCode(), i, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
    }

    fun formatGb(mb: Long): String =
        if (mb >= 1024) String.format(java.util.Locale.US, "%.1f GB", mb / 1024.0) else "$mb MB"
}
