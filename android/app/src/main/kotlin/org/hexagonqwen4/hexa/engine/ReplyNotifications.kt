package org.hexagonqwen4.hexa.engine

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import org.hexagonqwen4.hexa.MainActivity
import org.hexagonqwen4.hexa.R

/**
 * Tells you when a long reply (deep research, a big document) finishes or needs your OK while
 * Hexa is in the background. Tapping it opens that chat.
 */
object ReplyNotifications {
    private const val CHANNEL = "hexa_replies"
    private const val ID_BASE = 2000

    private fun ensureChannel(ctx: Context) {
        val nm = ctx.getSystemService(NotificationManager::class.java) ?: return
        if (nm.getNotificationChannel(CHANNEL) != null) return
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, "Replies", NotificationManager.IMPORTANCE_DEFAULT).apply {
                description = "When a reply finishes or needs your approval while Hexa is in the background."
                setShowBadge(true)
            }
        )
    }

    fun replyReady(ctx: Context, sessionId: String, title: String, reply: String) =
        post(ctx, sessionId, title, preview(reply).ifEmpty { "Reply ready" })

    fun needsApproval(ctx: Context, sessionId: String, title: String, action: String) =
        post(ctx, sessionId, title, "Needs your OK: $action")

    fun clear(ctx: Context, sessionId: String) {
        ctx.getSystemService(NotificationManager::class.java)?.cancel(ID_BASE + (sessionId.hashCode() and 0xFFFF))
    }

    private fun post(ctx: Context, sessionId: String, title: String, text: String) {
        if (ctx.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) return
        ensureChannel(ctx)
        val open = Intent(ctx, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            .putExtra(MainActivity.EXTRA_SESSION, sessionId)
        val pi = PendingIntent.getActivity(
            ctx, sessionId.hashCode(), open, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val n = Notification.Builder(ctx, CHANNEL)
            .setSmallIcon(R.drawable.ic_tile_hexa)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(Notification.BigTextStyle().bigText(text))
            .setContentIntent(pi)
            .setAutoCancel(true)
            .setCategory(Notification.CATEGORY_MESSAGE)
            .build()
        ctx.getSystemService(NotificationManager::class.java)?.notify(ID_BASE + (sessionId.hashCode() and 0xFFFF), n)
    }

    /** First ~160 characters of a reply with Markdown punctuation stripped. */
    fun preview(md: String): String {
        val plain = md.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("```") && !it.startsWith("|") && !it.matches(Regex("^[-*_]{3,}$")) }
            .joinToString(" ")
            .replace(Regex("[#*_`>]+"), "")
            .replace(Regex("\\[([^\\]]+)]\\([^)]*\\)"), "$1")
            .replace(Regex("\\s+"), " ")
            .trim()
        return if (plain.length > 160) plain.take(159).trimEnd() + "…" else plain
    }
}
