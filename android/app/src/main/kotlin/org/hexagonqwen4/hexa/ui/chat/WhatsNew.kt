package org.hexagonqwen4.hexa.ui.chat

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.VolumeUp
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.Functions
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.NotificationsActive
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.material.icons.outlined.PushPin
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import org.hexagonqwen4.hexa.ui.common.PrimaryButton
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType

/** Shown once after an update, and from Settings. Plain words, what to tap, nothing about internals. */
const val WHATS_NEW_VERSION = 7

private class NewThing(val icon: ImageVector, val title: String, val how: String)

private val newThings = listOf(
    NewThing(Icons.Outlined.Mic, "Talk instead of typing", "Tap the mic in an empty message box. It works offline once your phone has its speech pack."),
    NewThing(Icons.AutoMirrored.Outlined.VolumeUp, "Hear replies", "Tap the speaker under any reply. Tap it again to stop."),
    NewThing(Icons.Outlined.PhotoCamera, "Camera, photos and files", "The + button now offers your gallery, the camera or any file."),
    NewThing(Icons.Outlined.Share, "Share into Hexa", "Share text, a photo or a PDF from any app and pick Ask Hexa. It lands in a new chat, ready to ask about."),
    NewThing(Icons.Outlined.PushPin, "Find and keep chats", "Search now looks inside messages. Long-press a chat to pin it, share it or export it as Markdown."),
    NewThing(Icons.Outlined.NotificationsActive, "Pocket-friendly long replies", "A notification says when a reply is ready or needs your OK, and your unsent text is kept per chat."),
    NewThing(Icons.Outlined.Functions, "Math that reads like math", "Equations show as x², ½ and √2 instead of raw LaTeX."),
    NewThing(Icons.Outlined.AutoAwesome, "More from a stopped reply", "Stopped too early? Tap Continue. Long-press the app icon for New chat, Speak, Research and Start model."),
)

@Composable
fun WhatsNewContent(onDone: () -> Unit) {
    val c = Hexa.colors
    Column(
        Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 24.dp)
            .navigationBarsPadding()
            .padding(bottom = 16.dp),
    ) {
        Text("What's new in Hexa", style = HexaType.sheetTitle, color = c.ink)
        Spacer(Modifier.height(4.dp))
        Text("Everything below runs on your phone.", style = HexaType.small, color = c.inkMuted)
        Spacer(Modifier.height(20.dp))
        Column(verticalArrangement = Arrangement.spacedBy(18.dp)) {
            newThings.forEach { t ->
                Row(verticalAlignment = Alignment.Top) {
                    Box(
                        Modifier.size(40.dp).clip(RoundedCornerShape(12.dp)).background(c.raised),
                        contentAlignment = Alignment.Center,
                    ) { Icon(t.icon, null, tint = c.ink, modifier = Modifier.size(22.dp)) }
                    Spacer(Modifier.width(14.dp))
                    Column(Modifier.weight(1f)) {
                        Text(t.title, style = HexaType.body, color = c.ink)
                        Spacer(Modifier.height(2.dp))
                        Text(t.how, style = HexaType.small, color = c.inkMuted)
                    }
                }
            }
        }
        Spacer(Modifier.height(24.dp))
        PrimaryButton("Got it", onDone, Modifier.fillMaxWidth())
    }
}
