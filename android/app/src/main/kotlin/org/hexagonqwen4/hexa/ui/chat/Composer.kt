package org.hexagonqwen4.hexa.ui.chat

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.foundation.text.input.TextFieldLineLimits
import androidx.compose.foundation.text.input.TextFieldState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Lightbulb
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.isCtrlPressed
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import org.hexagonqwen4.hexa.chat.Attachment
import org.hexagonqwen4.hexa.data.LaptopPolicy
import org.hexagonqwen4.hexa.data.Reasoning
import org.hexagonqwen4.hexa.ui.common.HexaIconButton
import org.hexagonqwen4.hexa.skills.Skill
import org.hexagonqwen4.hexa.ui.skills.SkillChip
import org.hexagonqwen4.hexa.ui.skills.SlashSuggestions
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.input.clearText
import androidx.compose.foundation.content.MediaType
import androidx.compose.foundation.content.consume
import androidx.compose.foundation.content.contentReceiver
import androidx.compose.foundation.content.hasMediaType
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.material.icons.automirrored.outlined.InsertDriveFile
import androidx.compose.material.icons.outlined.Image
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import org.hexagonqwen4.hexa.ui.common.Segmented
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType

@OptIn(androidx.compose.foundation.ExperimentalFoundationApi::class)
@Composable
fun Composer(
    input: TextFieldState,
    generating: Boolean,
    attachment: Attachment?,
    attachmentLoading: Boolean,
    reasoning: Reasoning,
    onReasoning: (Reasoning) -> Unit,
    laptopBusy: Boolean,
    laptopPolicy: LaptopPolicy,
    onLaptopPolicy: (LaptopPolicy) -> Unit,
    placeholder: String,
    attach: AttachActions,
    onClearAttachment: () -> Unit,
    onSend: () -> Unit,
    onStop: () -> Unit,
    focusRequester: FocusRequester,
    modifier: Modifier = Modifier,
    activeSkill: Skill? = null,
    skills: List<Skill> = emptyList(),
    onPickSkill: (Skill?) -> Unit = {},
    onOpenSkills: () -> Unit = {},
    voice: VoiceUi = VoiceUi(),
    busyElsewhere: String? = null,
    onOpenBusy: () -> Unit = {},
    onPasteImage: (android.net.Uri) -> Unit = {},
) {
    val c = Hexa.colors
    val hasText by remember(input) { derivedStateOf { input.text.isNotBlank() } }
    val canSend = !generating && (hasText || attachment != null) && !attachmentLoading
    // "/" at the start, no space yet: offer matching skills.
    val slashQuery by remember(input) {
        derivedStateOf {
            val t = input.text
            if (t.length >= 1 && t[0] == '/' && t.none { it.isWhitespace() }) t.substring(1).toString().lowercase() else null
        }
    }

    Column(modifier.fillMaxWidth().padding(start = 10.dp, end = 10.dp, bottom = 8.dp, top = 4.dp)) {
        AnimatedVisibility(laptopBusy && !generating) {
            Row(
                Modifier.fillMaxWidth().padding(start = 6.dp, end = 2.dp, bottom = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(Modifier.size(8.dp).clip(CircleShape).background(c.stateLaptop))
                Spacer(Modifier.width(8.dp))
                Text("Laptop is using the model", style = HexaType.caption, color = c.inkMuted, modifier = Modifier.weight(1f))
                Segmented(
                    options = LaptopPolicy.entries.toList(),
                    selected = laptopPolicy,
                    label = { it.label },
                    onSelect = onLaptopPolicy,
                    modifier = Modifier.width(184.dp),
                )
            }
        }
        // The model is busy with another chat's reply: say so, so Stop isn't a mystery here.
        AnimatedVisibility(busyElsewhere != null) {
            Row(
                Modifier.fillMaxWidth().padding(start = 6.dp, end = 2.dp, bottom = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(Modifier.size(8.dp).clip(CircleShape).background(c.stateWarm))
                Spacer(Modifier.width(8.dp))
                Text(
                    "Replying in “${busyElsewhere ?: ""}”", style = HexaType.caption, color = c.inkMuted,
                    maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f),
                )
                Text(
                    "Open", style = HexaType.label, color = c.ink,
                    modifier = Modifier.clip(RoundedCornerShape(10.dp)).clickable(onClick = onOpenBusy)
                        .padding(horizontal = 12.dp, vertical = 12.dp),
                )
            }
        }
        val q = slashQuery
        if (q != null && skills.isNotEmpty()) {
            val matches = skills.filter { it.command.startsWith(q) || it.id.startsWith(q) || it.title.lowercase().startsWith(q) }
            SlashSuggestions(
                matches,
                onPick = { s -> onPickSkill(s); input.clearText() },
                modifier = Modifier.padding(bottom = 8.dp),
            )
        }
        Column(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(28.dp))
                .background(c.surface)
                .border(1.dp, c.line, RoundedCornerShape(28.dp))
        ) {
            if (attachment != null || attachmentLoading) {
                AttachmentChip(attachment, attachmentLoading, onClearAttachment)
            }
            BasicTextField(
                state = input,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 20.dp, end = 20.dp, top = 16.dp, bottom = 4.dp)
                    .focusRequester(focusRequester)
                    // Paste a screenshot, or insert an image from the keyboard: it becomes the attachment.
                    .contentReceiver { content ->
                        if (generating || !content.hasMediaType(MediaType.Image)) return@contentReceiver content
                        var taken = false
                        content.consume { item ->
                            val uri = item.uri
                            if (!taken && uri != null) { taken = true; onPasteImage(uri); true } else false
                        }
                    }
                    .onPreviewKeyEvent { e ->
                        if (e.type == KeyEventType.KeyDown && e.key == Key.Enter && e.isCtrlPressed) {
                            if (canSend) onSend(); true
                        } else false
                    }
                    .semantics { contentDescription = "Message" },
                textStyle = HexaType.body.copy(color = c.ink),
                cursorBrush = SolidColor(c.ink),
                keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
                lineLimits = TextFieldLineLimits.MultiLine(minHeightInLines = 1, maxHeightInLines = 7),
                decorator = { inner ->
                    Box {
                        if (input.text.isEmpty()) Text(placeholder, style = HexaType.body, color = c.inkFaint, maxLines = 1)
                        inner()
                    }
                },
            )
            Row(
                Modifier.fillMaxWidth().padding(start = 4.dp, end = 8.dp, bottom = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                AttachButton(attach, enabled = !generating)
                // Chips scroll sideways rather than squeezing the send button on narrow screens.
                Row(
                    Modifier.weight(1f).horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (skills.isNotEmpty() || activeSkill != null) {
                        SkillChip(activeSkill, onOpen = onOpenSkills, onClear = { onPickSkill(null) })
                    }
                    ReasoningChip(reasoning, onReasoning)
                }
                Spacer(Modifier.width(8.dp))
                val action = when {
                    generating -> ComposerAction.Stop
                    voice.listening -> ComposerAction.Listening
                    !hasText && attachment == null && !attachmentLoading && voice.available -> ComposerAction.Mic
                    else -> ComposerAction.Send
                }
                ActionButton(
                    action = action,
                    enabled = action != ComposerAction.Send || canSend,
                    level = voice.level,
                    onClick = {
                        when (action) {
                            ComposerAction.Send -> onSend()
                            ComposerAction.Stop -> onStop()
                            ComposerAction.Mic, ComposerAction.Listening -> voice.onMic()
                        }
                    },
                )
            }
        }
    }
}

@Composable
private fun AttachmentChip(att: Attachment?, loading: Boolean, onClear: () -> Unit) {
    val c = Hexa.colors
    Row(
        Modifier
            .padding(start = 12.dp, end = 12.dp, top = 12.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(c.raised)
            .padding(start = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        when {
            loading -> {
                CircularProgressIndicator(Modifier.size(20.dp), color = c.inkMuted, strokeWidth = 2.dp, trackColor = c.line)
                Spacer(Modifier.width(10.dp))
                Text("Preparing attachment…", style = HexaType.small, color = c.inkMuted, modifier = Modifier.padding(vertical = 14.dp))
                Spacer(Modifier.width(12.dp))
            }
            att is Attachment.Image -> {
                val preview = att.img.preview
                if (preview != null) {
                    Image(
                        preview.asImageBitmap(), null, contentScale = ContentScale.Crop,
                        modifier = Modifier.size(40.dp).clip(RoundedCornerShape(10.dp)),
                    )
                }
                Spacer(Modifier.width(10.dp))
                Column(Modifier.widthIn220()) {
                    Text(att.name, style = HexaType.small, color = c.ink, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text("${att.img.width} × ${att.img.height}", style = HexaType.caption, color = c.inkMuted)
                }
                HexaIconButton(Icons.Outlined.Close, "Remove attachment", onClear, tint = c.inkMuted, iconSize = 20.dp)
            }
            att is Attachment.Doc -> {
                Icon(Icons.Outlined.Description, null, tint = c.inkMuted, modifier = Modifier.size(24.dp))
                Spacer(Modifier.width(10.dp))
                Column(Modifier.widthIn220()) {
                    Text(att.name, style = HexaType.small, color = c.ink, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text(sizeLabel(att.bytes), style = HexaType.caption, color = c.inkMuted)
                }
                HexaIconButton(Icons.Outlined.Close, "Remove attachment", onClear, tint = c.inkMuted, iconSize = 20.dp)
            }
        }
    }
}

private fun Modifier.widthIn220() = this.padding(vertical = 8.dp).widthIn(max = 220.dp)

private fun sizeLabel(bytes: Int) = if (bytes >= 1024) "${maxOf(1, bytes / 1024)} KB" else "$bytes B"

@Composable
private fun ReasoningChip(value: Reasoning, onChange: (Reasoning) -> Unit) {
    val c = Hexa.colors
    var open by remember { mutableStateOf(false) }
    Box {
        Row(
            Modifier
                .minimumInteractiveComponentSize()
                .heightIn(min = 40.dp)
                .clip(RoundedCornerShape(20.dp))
                .background(if (value.think) c.raised else androidx.compose.ui.graphics.Color.Transparent)
                .border(1.dp, c.line, RoundedCornerShape(20.dp))
                .clickable(role = Role.Button, onClickLabel = "Change thinking") { open = true }
                .padding(start = 10.dp, end = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(Icons.Outlined.Lightbulb, null, tint = if (value.think) c.ink else c.inkMuted, modifier = Modifier.size(20.dp))
            Spacer(Modifier.width(6.dp))
            Text(
                when (value) { Reasoning.Off -> "Thinking off"; Reasoning.Low -> "Think briefly"; Reasoning.High -> "Think deeply" },
                style = HexaType.label, color = if (value.think) c.ink else c.inkMuted,
            )
        }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            ReasoningOption(Reasoning.Off, "Thinking off", "Answers right away. Fastest.", value, onChange) { open = false }
            ReasoningOption(Reasoning.Low, "Think briefly", "Reasons for up to about a thousand tokens.", value, onChange) { open = false }
            ReasoningOption(Reasoning.High, "Think deeply", "Reasons for as long as it needs.", value, onChange) { open = false }
        }
    }
}

@Composable
private fun ReasoningOption(
    opt: Reasoning, title: String, detail: String, current: Reasoning,
    onChange: (Reasoning) -> Unit, close: () -> Unit,
) {
    val c = Hexa.colors
    DropdownMenuItem(
        text = {
            Column(Modifier.padding(vertical = 4.dp)) {
                Text(title, style = HexaType.body, color = c.ink)
                Text(detail, style = HexaType.caption, color = c.inkMuted)
            }
        },
        trailingIcon = { if (opt == current) Icon(Icons.Outlined.Check, null, tint = c.ink) },
        onClick = { onChange(opt); close() },
    )
}

/** What the attach (+) button offers. */
class AttachActions(
    val onPhoto: () -> Unit = {},
    val onCamera: () -> Unit = {},
    val onFile: () -> Unit = {},
    val cameraAvailable: Boolean = true,
)

/** Voice input state for the composer's mic button. */
class VoiceUi(
    val available: Boolean = false,
    val listening: Boolean = false,
    val level: Float = 0f,
    val onMic: () -> Unit = {},
)

@Composable
private fun AttachButton(actions: AttachActions, enabled: Boolean) {
    val c = Hexa.colors
    var open by remember { mutableStateOf(false) }
    Box {
        HexaIconButton(Icons.Outlined.Add, "Attach a photo or file", { open = true }, enabled = enabled, tint = c.ink)
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            AttachOption(Icons.Outlined.Image, "Photo", "Pick from your gallery") { open = false; actions.onPhoto() }
            if (actions.cameraAvailable) {
                AttachOption(Icons.Outlined.PhotoCamera, "Camera", "Take a photo now") { open = false; actions.onCamera() }
            }
            AttachOption(Icons.AutoMirrored.Outlined.InsertDriveFile, "File", "PDF, Word, text or code") { open = false; actions.onFile() }
        }
    }
}

@Composable
private fun AttachOption(icon: ImageVector, title: String, detail: String, onClick: () -> Unit) {
    val c = Hexa.colors
    DropdownMenuItem(
        leadingIcon = { Icon(icon, null, tint = c.ink) },
        text = {
            Column(Modifier.padding(vertical = 4.dp)) {
                Text(title, style = HexaType.body, color = c.ink)
                Text(detail, style = HexaType.caption, color = c.inkMuted)
            }
        },
        onClick = onClick,
    )
}

private enum class ComposerAction { Send, Stop, Mic, Listening }

/** Send, Stop, Mic (empty composer) and Listening share one spot, like most messaging apps. */
@Composable
private fun ActionButton(action: ComposerAction, enabled: Boolean, level: Float, onClick: () -> Unit) {
    val c = Hexa.colors
    val filled = enabled && (action == ComposerAction.Send || action == ComposerAction.Stop || action == ComposerAction.Listening)
    val ring by animateFloatAsState(if (action == ComposerAction.Listening) 1f + level * 0.45f else 1f, tween(90), label = "micRing")
    val label = when (action) {
        ComposerAction.Send -> "Send message"
        ComposerAction.Stop -> "Stop generating"
        ComposerAction.Mic -> "Speak a message"
        ComposerAction.Listening -> "Stop listening"
    }
    Box(Modifier.minimumInteractiveComponentSize(), contentAlignment = Alignment.Center) {
        if (action == ComposerAction.Listening) {
            Box(
                Modifier.size(44.dp)
                    .graphicsLayer { scaleX = ring; scaleY = ring; alpha = 0.35f }
                    .clip(CircleShape).background(c.danger)
            )
        }
        Box(
            Modifier
                .size(44.dp)
                .clip(CircleShape)
                .background(
                    when {
                        action == ComposerAction.Listening -> c.danger
                        filled -> c.ink
                        else -> c.raised
                    }
                )
                .clickable(enabled = enabled, role = Role.Button, onClickLabel = label, onClick = onClick)
                .semantics { contentDescription = label },
            contentAlignment = Alignment.Center,
        ) {
            AnimatedContent(
                targetState = action,
                transitionSpec = { (fadeIn(tween(140)) + scaleIn(tween(140), 0.6f)) togetherWith (fadeOut(tween(100)) + scaleOut(tween(100), 0.6f)) },
                label = "composerAction",
            ) { a ->
                when (a) {
                    ComposerAction.Stop -> Box(Modifier.size(14.dp).clip(RoundedCornerShape(3.dp)).background(c.bg))
                    ComposerAction.Listening -> Box(Modifier.size(14.dp).clip(RoundedCornerShape(3.dp)).background(c.bg))
                    ComposerAction.Mic -> Icon(Icons.Outlined.Mic, null, tint = c.ink, modifier = Modifier.size(24.dp))
                    ComposerAction.Send -> Icon(Icons.Outlined.ArrowUpward, null, tint = if (enabled) c.bg else c.inkFaint, modifier = Modifier.size(24.dp))
                }
            }
        }
    }
}
