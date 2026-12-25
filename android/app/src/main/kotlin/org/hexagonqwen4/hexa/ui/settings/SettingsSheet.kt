package org.hexagonqwen4.hexa.ui.settings

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.LifecycleResumeEffect
import org.hexagonqwen4.hexa.FileTools
import org.hexagonqwen4.hexa.ShizukuBridge
import org.hexagonqwen4.hexa.data.Sampling
import org.hexagonqwen4.hexa.data.ThemeMode
import org.hexagonqwen4.hexa.data.TextSize
import org.hexagonqwen4.hexa.engine.EngineUi
import org.hexagonqwen4.hexa.ui.common.Hairline
import org.hexagonqwen4.hexa.ui.common.SectionLabel
import org.hexagonqwen4.hexa.ui.common.Segmented
import org.hexagonqwen4.hexa.ui.common.SwitchRow
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType

@Composable
fun SettingsSheetContent(
    ui: EngineUi,
    generating: Boolean,
    sampling: Sampling,
    onSampling: (Sampling) -> Unit,
    web: Boolean, onWeb: (Boolean) -> Unit,
    files: Boolean, onFiles: (Boolean) -> Unit,
    shell: Boolean, onShell: (Boolean) -> Unit,
    theme: ThemeMode, onTheme: (ThemeMode) -> Unit,
    loopPref: String,
    activeInstructions: Int,
    onPrecision: (String) -> Unit,
    onMtp: (Boolean) -> Unit,
    onLoop: (String) -> Unit,
    onOpenWorkspace: () -> Unit,
    speakAfterVoice: Boolean = true,
    onSpeakAfterVoice: (Boolean) -> Unit = {},
    textSize: TextSize = TextSize.Default,
    onTextSize: (TextSize) -> Unit = {},
    onWhatsNew: () -> Unit = {},
) {
    val c = Hexa.colors
    val ctx = LocalContext.current
    val st = ui.status
    val engineEditable = st.reachable && !generating

    // Re-read permission states whenever we come back from system settings / Shizuku.
    var tick by remember { mutableIntStateOf(0) }
    LifecycleResumeEffect(Unit) { tick++; onPauseOrDispose { } }
    DisposableEffect(Unit) {
        val l = Runnable { tick++ }
        ShizukuBridge.addListener(l)
        onDispose { ShizukuBridge.removeListener(l) }
    }
    @Suppress("UNUSED_VARIABLE") val t = tick
    val fileAccess = runCatching { FileTools.hasAccess() }.getOrDefault(false)
    val shizukuAlive = runCatching { ShizukuBridge.isBinderAlive() }.getOrDefault(false)
    val shizukuGranted = shizukuAlive && runCatching { ShizukuBridge.isPermissionGranted() }.getOrDefault(false)

    Column(
        Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(start = 20.dp, end = 20.dp, bottom = 16.dp)
            .navigationBarsPadding()
    ) {
        Text("Settings", style = HexaType.sheetTitle, color = c.ink)
        Spacer(Modifier.height(20.dp))

        SectionLabel("Dense weights")
        Segmented(listOf("4bit", "8bit"), st.mode, { if (it == "4bit") "4-bit · faster" else "8-bit · sharper" }, onPrecision, enabled = engineEditable)
        Text(
            "Switching reloads the model on the next message.",
            style = HexaType.caption, color = c.inkFaint, modifier = Modifier.padding(top = 8.dp, start = 4.dp),
        )
        Spacer(Modifier.height(12.dp))
        SwitchRow(
            "Multi-token prediction",
            checked = st.mtp,
            onChange = onMtp,
            subtitle = "Drafts several tokens at once for faster replies.",
            enabled = engineEditable,
        )
        if (st.loopAvailable) {
            Spacer(Modifier.height(12.dp))
            SectionLabel("Looped refinement")
            val active = if (st.reachable) st.loopMode else loopPref
            Segmented(listOf("off", "auto", "t3"), active, {
                when (it) { "auto" -> "Auto"; "t3" -> "Always 3×"; else -> "Off" }
            }, onLoop, enabled = engineEditable)
        }

        Spacer(Modifier.height(24.dp))
        SectionLabel("Replies")
        Segmented(Sampling.entries.toList(), sampling, { it.label }, onSampling)
        Spacer(Modifier.height(8.dp))
        SwitchRow(
            "Read replies aloud after you speak", speakAfterVoice, onSpeakAfterVoice,
            subtitle = "Send by voice, hear the answer. Typed messages stay silent.",
        )

        Spacer(Modifier.height(24.dp))
        SectionLabel("Tools the model can use")
        SwitchRow("Web search and pages", web, onWeb, subtitle = "Runs automatically.")
        SwitchRow(
            "Files on this phone",
            files && fileAccess,
            { want -> if (want && !fileAccess) openAllFilesAccess(ctx) else onFiles(want) },
            subtitle = if (fileAccess) "Reading runs automatically. Writing asks you first." else "Needs All files access. Tap to grant.",
        )
        SwitchRow(
            "Shell via Shizuku",
            shell && shizukuGranted,
            { want ->
                onShell(want)
                if (want && shizukuAlive && !shizukuGranted) ShizukuBridge.requestPermission()
            },
            subtitle = when {
                !shizukuAlive -> "Start the Shizuku app to use this."
                !shizukuGranted -> "Tap to authorize Hexa in Shizuku."
                else -> "Read-only commands run automatically. Anything else asks you first."
            },
            enabled = shizukuAlive,
        )

        Spacer(Modifier.height(16.dp))
        Row(
            Modifier
                .fillMaxWidth()
                .heightIn(min = 60.dp)
                .clip(RoundedCornerShape(14.dp))
                .clickable(onClick = onOpenWorkspace)
                .padding(horizontal = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(Icons.Outlined.Description, null, tint = c.inkMuted, modifier = Modifier.size(22.dp))
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text("Instructions and skills", style = HexaType.body, color = c.ink)
                Text(
                    if (activeInstructions > 0) "$activeInstructions active · applied to new chats" else "Applied to new chats",
                    style = HexaType.caption, color = c.inkMuted,
                )
            }
            Icon(Icons.AutoMirrored.Outlined.KeyboardArrowRight, null, tint = c.inkMuted)
        }

        Spacer(Modifier.height(16.dp))
        Hairline()
        Spacer(Modifier.height(20.dp))
        SectionLabel("Appearance")
        Segmented(ThemeMode.entries.toList(), theme, { it.label }, onTheme)
        Spacer(Modifier.height(16.dp))
        Text("Chat text size", style = HexaType.small, color = c.inkMuted, modifier = Modifier.padding(bottom = 8.dp))
        Segmented(TextSize.entries.toList(), textSize, { it.label }, onTextSize)
        Spacer(Modifier.height(12.dp))
        Row(
            Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp)
                .clip(RoundedCornerShape(12.dp))
                .clickable(onClick = onWhatsNew)
                .padding(vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("What's new in this version", style = HexaType.body, color = c.ink, modifier = Modifier.weight(1f))
            Icon(Icons.AutoMirrored.Outlined.KeyboardArrowRight, null, tint = c.inkMuted)
        }
    }
}

private fun openAllFilesAccess(ctx: Context) {
    val i = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:${ctx.packageName}"))
        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    try { ctx.startActivity(i) } catch (_: Exception) {
        ctx.startActivity(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }
}
