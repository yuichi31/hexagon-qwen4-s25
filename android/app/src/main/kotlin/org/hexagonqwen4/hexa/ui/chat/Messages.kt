package org.hexagonqwen4.hexa.ui.chat

import android.graphics.BitmapFactory
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.wrapContentHeight
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Folder
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.automirrored.outlined.ManageSearch
import androidx.compose.material.icons.automirrored.outlined.NoteAdd
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Terminal
import androidx.compose.material.icons.outlined.Build
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material.icons.outlined.Close
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.material.icons.outlined.Bolt
import androidx.compose.material.icons.outlined.Lightbulb
import androidx.compose.material.icons.outlined.MoreHoriz
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material.icons.outlined.StopCircle
import androidx.compose.material.icons.automirrored.outlined.VolumeUp
import androidx.compose.runtime.Immutable
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.hexagonqwen4.hexa.chat.ApprovalRequest
import org.hexagonqwen4.hexa.chat.ChatMessage
import org.hexagonqwen4.hexa.chat.LivePhase
import org.hexagonqwen4.hexa.chat.LiveTurn
import org.hexagonqwen4.hexa.chat.ToolStep
import org.hexagonqwen4.hexa.engine.EnginePhase
import org.hexagonqwen4.hexa.ui.common.HexaIconButton
import org.hexagonqwen4.hexa.ui.common.HexagonGlyph
import org.hexagonqwen4.hexa.ui.common.PrimaryButton
import org.hexagonqwen4.hexa.ui.markdown.MarkdownText
import org.hexagonqwen4.hexa.ui.skills.PlanCard
import org.hexagonqwen4.hexa.ui.skills.skillIcon
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType
import java.util.Locale

// ------------------------------------------------------------------------------------- user

@Composable
fun UserBubble(msg: ChatMessage, canEdit: Boolean, onEdit: () -> Unit) {
    val c = Hexa.colors
    val clipboard = LocalClipboardManager.current
    val haptics = LocalHapticFeedback.current
    var viewing by remember { mutableStateOf(false) }
    var menu by remember { mutableStateOf(false) }
    Row(Modifier.fillMaxWidth().padding(start = 48.dp), horizontalArrangement = Arrangement.End) {
        Box {
            Column(
                Modifier
                    .clip(RoundedCornerShape(topStart = 22.dp, topEnd = 22.dp, bottomStart = 22.dp, bottomEnd = 6.dp))
                    .background(c.userBubble)
                    .combinedClickable(
                        onClick = {},
                        onLongClick = { haptics.performHapticFeedback(HapticFeedbackType.LongPress); menu = true },
                        onLongClickLabel = "Message options",
                    )
                    .padding(horizontal = 16.dp, vertical = 11.dp),
                horizontalAlignment = Alignment.End,
            ) {
                msg.imagePath?.let { path ->
                    Thumbnail(path, onOpen = { viewing = true })
                    if (viewing) ImageViewer(path) { viewing = false }
                    if (msg.text.isNotEmpty()) Spacer(Modifier.height(8.dp))
                }
                msg.docName?.let { name ->
                    DocChip(name)
                    if (msg.text.isNotEmpty()) Spacer(Modifier.height(8.dp))
                }
                if (msg.text.isNotEmpty()) Text(msg.text, style = HexaType.body, color = c.ink)
            }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                DropdownMenuItem(
                    text = { Text("Copy") },
                    leadingIcon = { Icon(Icons.Outlined.ContentCopy, null) },
                    onClick = { clipboard.setText(AnnotatedString(msg.text)); menu = false },
                )
                if (canEdit) DropdownMenuItem(
                    text = { Text("Edit and resend") },
                    leadingIcon = { Icon(Icons.Outlined.Edit, null) },
                    onClick = { menu = false; onEdit() },
                )
            }
        }
    }
}

@Composable
private fun Thumbnail(path: String, onOpen: () -> Unit = {}) {
    val bmp by produceState<android.graphics.Bitmap?>(null, path) {
        value = withContext(Dispatchers.IO) { runCatching { BitmapFactory.decodeFile(path) }.getOrNull() }
    }
    val b = bmp
    if (b != null) {
        Image(
            b.asImageBitmap(), contentDescription = "Attached image",
            contentScale = ContentScale.Crop,
            modifier = Modifier
                .widthIn(max = 240.dp)
                .heightIn(max = 240.dp)
                .clip(RoundedCornerShape(14.dp))
                .clickable(onClickLabel = "View full screen", onClick = onOpen),
        )
    } else {
        Box(Modifier.size(120.dp).clip(RoundedCornerShape(14.dp)).background(Hexa.colors.raised))
    }
}

@Composable
private fun DocChip(name: String) {
    val c = Hexa.colors
    Row(
        Modifier.clip(RoundedCornerShape(12.dp)).background(c.raised).padding(horizontal = 10.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Outlined.Description, null, tint = c.inkMuted, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(8.dp))
        Text(name, style = HexaType.small, color = c.ink, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

// --------------------------------------------------------------------------------- assistant

/** Everything a reply's action row can do; built once per screen so items stay skippable. */
@Immutable
class MessageActions(
    val onRegenerate: () -> Unit = {},
    val onEdit: () -> Unit = {},
    val onContinue: () -> Unit = {},
    val onSpeak: (ChatMessage) -> Unit = {},
    val onShare: (String) -> Unit = {},
    val onDetails: (ChatMessage) -> Unit = {},
    /** Regenerate with thinking switched on (true) or off (false). */
    val onRetryThinking: (Boolean) -> Unit = {},
)

@Composable
fun AssistantBlock(
    msg: ChatMessage,
    isLast: Boolean,
    canRegenerate: Boolean,
    actions: MessageActions,
    speaking: Boolean = false,
) {
    val c = Hexa.colors
    val clipboard = LocalClipboardManager.current
    var copied by remember { mutableStateOf(false) }
    var more by remember { mutableStateOf(false) }
    LaunchedEffect(copied) { if (copied) { delay(1500); copied = false } }
    Column(Modifier.fillMaxWidth()) {
        if (msg.plan.isNotEmpty()) { PlanCard(msg.plan, live = false); Spacer(Modifier.height(10.dp)) }
        if (msg.tools.isNotEmpty()) { ToolSteps(msg.tools, live = false, skillId = msg.loadedSkill); Spacer(Modifier.height(10.dp)) }
        if (msg.think.isNotEmpty()) { ThinkCard(msg.think, live = false, seconds = msg.thinkMs / 1000.0, writing = true); Spacer(Modifier.height(12.dp)) }
        when {
            msg.text.isNotEmpty() -> SelectionContainer { MarkdownText(msg.text, streaming = false) }
            msg.error == null && msg.stopped -> Text("Stopped before replying.", style = HexaType.body, color = c.inkMuted)
            msg.error == null -> Text("No reply.", style = HexaType.body, color = c.inkMuted)
        }
        if (msg.error != null) {
            Spacer(Modifier.height(if (msg.text.isEmpty()) 0.dp else 10.dp))
            ErrorNote(msg.error, onRetry = if (isLast) actions.onRegenerate else null)
        }
        // A reply you stopped can carry on: the engine still holds what it wrote so far.
        if (isLast && canRegenerate && msg.stopped && msg.error == null && (msg.text.isNotEmpty() || msg.think.isNotEmpty())) {
            Spacer(Modifier.height(10.dp))
            ContinueChip(actions.onContinue)
        }
        if (msg.error == null) {
            Row(
                Modifier.fillMaxWidth().padding(top = 4.dp).offset(x = (-12).dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (msg.text.isNotEmpty()) {
                    HexaIconButton(
                        if (copied) Icons.Outlined.Check else Icons.Outlined.ContentCopy,
                        if (copied) "Copied" else "Copy reply",
                        onClick = { clipboard.setText(AnnotatedString(msg.text)); copied = true },
                        tint = if (copied) c.stateWarm else c.inkMuted, iconSize = 20.dp,
                    )
                    HexaIconButton(
                        if (speaking) Icons.Outlined.StopCircle else Icons.AutoMirrored.Outlined.VolumeUp,
                        if (speaking) "Stop reading" else "Read aloud",
                        onClick = { actions.onSpeak(msg) },
                        tint = if (speaking) c.ink else c.inkMuted, iconSize = 20.dp,
                    )
                }
                if (isLast && canRegenerate) {
                    HexaIconButton(Icons.Outlined.Refresh, "Regenerate reply", actions.onRegenerate, tint = c.inkMuted, iconSize = 20.dp)
                    HexaIconButton(Icons.Outlined.Edit, "Edit prompt and resend", actions.onEdit, tint = c.inkMuted, iconSize = 20.dp)
                }
                Box {
                    HexaIconButton(Icons.Outlined.MoreHoriz, "More options", { more = true }, tint = c.inkMuted, iconSize = 20.dp)
                    DropdownMenu(expanded = more, onDismissRequest = { more = false }) {
                        if (msg.text.isNotEmpty()) DropdownMenuItem(
                            text = { Text("Share") },
                            leadingIcon = { Icon(Icons.Outlined.Share, null) },
                            onClick = { more = false; actions.onShare(msg.text) },
                        )
                        if (isLast && canRegenerate) {
                            DropdownMenuItem(
                                text = { Text("Retry, thinking deeply") },
                                leadingIcon = { Icon(Icons.Outlined.Lightbulb, null) },
                                onClick = { more = false; actions.onRetryThinking(true) },
                            )
                            DropdownMenuItem(
                                text = { Text("Retry without thinking") },
                                leadingIcon = { Icon(Icons.Outlined.Bolt, null) },
                                onClick = { more = false; actions.onRetryThinking(false) },
                            )
                        }
                        DropdownMenuItem(
                            text = { Text("Details") },
                            leadingIcon = { Icon(Icons.Outlined.Info, null) },
                            onClick = { more = false; actions.onDetails(msg) },
                        )
                    }
                }
                val stats = statsLine(msg)
                if (stats.isNotEmpty()) {
                    // Full figures when they fit, decode speed alone on narrow phones; tap for everything.
                    val measurer = rememberTextMeasurer()
                    val density = LocalDensity.current
                    BoxWithConstraints(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
                        val fullPx = remember(stats, density) { measurer.measure(stats, HexaType.caption).size.width }
                        val fits = with(density) { fullPx + 8.dp.roundToPx() <= maxWidth.roundToPx() }
                        Text(
                            if (fits) stats else shortStats(msg),
                            style = HexaType.caption, color = c.inkFaint, maxLines = 1, softWrap = false,
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .clickable(onClickLabel = "Show reply details") { actions.onDetails(msg) }
                                .padding(horizontal = 4.dp, vertical = 12.dp),
                        )
                    }
                } else Spacer(Modifier.weight(1f))
            }
        }
    }
}

@Composable
private fun ContinueChip(onClick: () -> Unit) {
    val c = Hexa.colors
    Row(
        Modifier
            .heightIn(min = 44.dp)
            .clip(RoundedCornerShape(22.dp))
            .border(1.dp, c.line, RoundedCornerShape(22.dp))
            .clickable(onClickLabel = "Continue the reply", onClick = onClick)
            .padding(start = 12.dp, end = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Outlined.PlayArrow, null, tint = c.ink, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(6.dp))
        Text("Continue", style = HexaType.label, color = c.ink)
    }
}

private fun shortStats(m: ChatMessage): String =
    if (m.tokS > 0.05) String.format(Locale.US, "%.1f t/s", m.tokS) else statsLine(m)

/** Everything we know about how a reply was made. */
@Composable
fun ReplyDetailsDialog(msg: ChatMessage, onDismiss: () -> Unit) {
    val c = Hexa.colors
    val rows = buildList {
        if (msg.prefillTokS > 0.05) add("Reading your message" to String.format(Locale.US, "%.0f tokens/s", msg.prefillTokS))
        if (msg.tokS > 0.05) add("Writing the reply" to String.format(Locale.US, "%.1f tokens/s", msg.tokS))
        if (msg.tokens > 0) add("Tokens written" to "%,d".format(Locale.US, msg.tokens))
        if (msg.tokS > 0.05 && msg.tokens > 0) add("Writing time" to formatDuration(msg.tokens / msg.tokS))
        if (msg.thinkMs > 0) add("Thinking time" to formatDuration(msg.thinkMs / 1000.0))
        if (msg.loopTAvg > 1.01) add("Loop speed-up" to String.format(Locale.US, "%.2f× tokens per step", msg.loopTAvg))
        if (msg.tools.isNotEmpty()) add("Tools used" to "${msg.tools.size}")
        msg.loadedSkill?.let { add("Skill" to it) }
        add("Words" to "%,d".format(Locale.US, msg.text.split(Regex("\\s+")).count { it.isNotBlank() }))
        if (msg.stopped) add("Status" to "Stopped early")
    }
    androidx.compose.material3.AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Reply details") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                rows.forEach { (k, v) ->
                    Row(Modifier.fillMaxWidth()) {
                        Text(k, style = HexaType.small, color = c.inkMuted, modifier = Modifier.weight(1f))
                        Text(v, style = HexaType.small, color = c.ink)
                    }
                }
            }
        },
        confirmButton = { androidx.compose.material3.TextButton(onClick = onDismiss) { Text("Done") } },
        containerColor = c.surface,
    )
}

private fun formatDuration(sec: Double): String = when {
    sec < 1 -> String.format(Locale.US, "%.1f s", sec)
    sec < 60 -> String.format(Locale.US, "%.0f s", sec)
    else -> String.format(Locale.US, "%d min %02d s", (sec / 60).toInt(), (sec % 60).toInt())
}

private fun statsLine(m: ChatMessage): String {
    val parts = ArrayList<String>(3)
    if (m.prefillTokS > 0.05) parts += String.format(Locale.US, "%.0f t/s prefill", m.prefillTokS)
    if (m.tokS > 0.05) parts += String.format(Locale.US, "%.1f t/s decode", m.tokS)
    if (m.loopTAvg > 1.01) parts += String.format(Locale.US, "%.1f× loop", m.loopTAvg)
    return parts.joinToString(" · ")
}

@Composable
private fun ErrorNote(message: String, onRetry: (() -> Unit)?) {
    val c = Hexa.colors
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(c.danger.copy(alpha = 0.10f))
            .border(1.dp, c.danger.copy(alpha = 0.35f), RoundedCornerShape(14.dp))
            .padding(start = 14.dp, end = 6.dp, top = 6.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Outlined.ErrorOutline, null, tint = c.danger, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(10.dp))
        Text(message, style = HexaType.small, color = c.ink, modifier = Modifier.weight(1f).padding(vertical = 8.dp))
        if (onRetry != null) {
            Text(
                "Try again",
                style = HexaType.label,
                color = c.ink,
                modifier = Modifier
                    .clip(RoundedCornerShape(10.dp))
                    .clickable(onClick = onRetry)
                    .padding(horizontal = 12.dp, vertical = 12.dp),
            )
        }
    }
}

// ------------------------------------------------------------------------------- live reply

@Composable
fun LiveBlock(live: LiveTurn, onApprove: (Boolean) -> Unit) {
    val c = Hexa.colors
    Column(Modifier.fillMaxWidth()) {
        if (live.plan.isNotEmpty()) { PlanCard(live.plan, live = true); Spacer(Modifier.height(10.dp)) }
        if (live.tools.isNotEmpty()) { ToolSteps(live.tools, live = true); Spacer(Modifier.height(10.dp)) }
        if (live.think.isNotEmpty()) {
            val writing = live.text.isNotEmpty() || live.thinkEndMs != 0L
            val secs = if (writing && live.thinkEndMs != 0L) (live.thinkEndMs - live.thinkStartMs) / 1000.0 else -1.0
            ThinkCard(live.think, live = !writing, seconds = secs, writing = writing, startMs = live.thinkStartMs)
            Spacer(Modifier.height(12.dp))
        }
        live.approval?.let { ApprovalCard(it, onApprove); Spacer(Modifier.height(12.dp)) }
        if (live.text.isNotEmpty()) {
            MarkdownText(live.text, streaming = true)
        } else if (live.think.isEmpty() && live.approval == null && live.phase !is LivePhase.Tool) {
            PhaseLine(live.phase)
        }
    }
}

@Composable
private fun PhaseLine(phase: LivePhase) {
    val c = Hexa.colors
    val (label, glyph) = when (phase) {
        LivePhase.Connecting -> "Starting…" to EnginePhase.Generating
        LivePhase.WaitingForLaptop -> "Waiting for the laptop's request to finish…" to EnginePhase.Serving
        LivePhase.Waking -> "Loading the model into memory…" to EnginePhase.Waking
        LivePhase.ReadingImage -> "Looking at the image…" to EnginePhase.Generating
        is LivePhase.Reading -> (if (phase.total > 64) String.format(Locale.US, "Reading your message · %,d of %,d tokens", phase.done, phase.total) else "Reading your message…") to EnginePhase.Generating
        LivePhase.Thinking, LivePhase.Writing, LivePhase.Approval, is LivePhase.Tool -> "Working…" to EnginePhase.Generating
    }
    val color = when (glyph) {
        EnginePhase.Waking -> c.stateWaking
        EnginePhase.Serving -> c.stateLaptop
        else -> c.inkMuted
    }
    Column(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            HexagonGlyph(glyph, color, 18.dp)
            Spacer(Modifier.width(10.dp))
            Text(label, style = HexaType.small, color = c.inkMuted)
        }
        if (phase is LivePhase.Reading && phase.total > 64) {
            Spacer(Modifier.height(10.dp))
            LinearProgressIndicator(
                progress = { (phase.done.toFloat() / phase.total).coerceIn(0f, 1f) },
                modifier = Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(2.dp)),
                color = c.inkMuted, trackColor = c.raised, drawStopIndicator = {},
            )
        }
    }
}

// ----------------------------------------------------------------------------------- think

/**
 * Reasoning card. While the model thinks: a muted three-line window that follows the newest
 * thought. Once the answer starts it folds to one line ("Thought for 4.2s"); tap to read it all.
 */
@Composable
fun ThinkCard(text: String, live: Boolean, seconds: Double, writing: Boolean, startMs: Long = 0L) {
    val c = Hexa.colors
    var expanded by rememberSaveable { mutableStateOf(false) }
    val elapsed by produceState(0.0, live, startMs) {
        while (live && startMs > 0) {
            value = (android.os.SystemClock.elapsedRealtime() - startMs) / 1000.0
            delay(100)
        }
    }
    val header = when {
        live -> String.format(Locale.US, "Thinking · %.1fs", elapsed)
        seconds > 0 -> String.format(Locale.US, "Thought for %.1fs", seconds)
        else -> "Thought process"
    }
    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(c.surface)
            .border(1.dp, c.line, RoundedCornerShape(14.dp))
            .animateContentSize(tween(220))
    ) {
        Row(
            Modifier
                .fillMaxWidth()
                .clickable(onClickLabel = if (expanded) "Hide reasoning" else "Show reasoning") { expanded = !expanded }
                .padding(start = 14.dp, end = 8.dp, top = 12.dp, bottom = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(header, style = HexaType.label, color = c.inkMuted, modifier = Modifier.weight(1f))
            Icon(
                Icons.Outlined.ExpandMore, null, tint = c.inkMuted,
                modifier = Modifier.size(22.dp).rotate(if (expanded) 180f else 0f),
            )
        }
        when {
            expanded -> SelectionContainer {
                Text(
                    text, style = HexaType.small, color = c.inkMuted,
                    modifier = Modifier.padding(start = 14.dp, end = 14.dp, bottom = 14.dp),
                )
            }
            live -> ThinkTail(text)
        }
    }
}

@Composable
private fun ThinkTail(text: String) {
    val c = Hexa.colors
    // Bottom-anchored window: the newest lines stay in view and older ones slide up under the fade.
    val tail = remember(text) { if (text.length > 900) text.substring(text.length - 900) else text }
    Box(
        Modifier
            .fillMaxWidth()
            .height(64.dp)
            .padding(start = 14.dp, end = 14.dp, bottom = 12.dp)
            .clipToBounds()
    ) {
        Text(
            tail, style = HexaType.small, color = c.inkFaint,
            modifier = Modifier.fillMaxWidth().align(Alignment.BottomStart)
                .wrapContentHeight(align = Alignment.Bottom, unbounded = true),
        )
        Box(
            Modifier.fillMaxWidth().height(20.dp)
                .background(Brush.verticalGradient(listOf(c.surface, c.surface.copy(alpha = 0f))))
        )
    }
}

// ----------------------------------------------------------------------------------- tools

/**
 * Tool activity. Skill loads show as a one-line note. A finished reply folds more than three
 * tool calls into one summary row; a live one shows the latest four.
 */
@Composable
fun ToolSteps(steps: List<ToolStep>, live: Boolean, skillId: String? = null) {
    val c = Hexa.colors
    val skillSteps = steps.filter { it.kind.startsWith("skill") }
    val other = steps.filter { !it.kind.startsWith("skill") }
    var open by rememberSaveable { mutableStateOf(false) }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        skillSteps.forEach { st ->
            val id = st.kind.removePrefix("skill").removePrefix(":").ifEmpty { skillId }
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 2.dp)) {
                Icon(skillIcon(id), null, tint = c.inkMuted, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text(st.label.replace("Using skill: ", "Using ") + " skill", style = HexaType.caption, color = c.inkMuted)
            }
        }
        when {
            other.isEmpty() -> {}
            live && other.size > 4 -> {
                Text("${other.size - 4} earlier steps", style = HexaType.caption, color = c.inkFaint, modifier = Modifier.padding(start = 4.dp))
                other.takeLast(4).forEachIndexed { i, s -> androidx.compose.runtime.key(other.size - 4 + i) { ToolRow(s) } }
            }
            !live && other.size > 3 -> {
                Row(
                    Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(c.surface)
                        .border(1.dp, c.line, RoundedCornerShape(12.dp))
                        .clickable(onClickLabel = if (open) "Hide tool steps" else "Show tool steps") { open = !open }
                        .padding(start = 12.dp, end = 8.dp)
                        .heightIn(min = 44.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(Icons.Outlined.Build, null, tint = c.inkMuted, modifier = Modifier.size(20.dp))
                    Spacer(Modifier.width(10.dp))
                    Text(toolSummary(other), style = HexaType.small, color = c.ink, modifier = Modifier.weight(1f),
                        maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Icon(Icons.Outlined.ExpandMore, null, tint = c.inkMuted, modifier = Modifier.size(22.dp).rotate(if (open) 180f else 0f))
                }
                AnimatedVisibility(open, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        other.forEachIndexed { i, s -> androidx.compose.runtime.key(i) { ToolRow(s) } }
                    }
                }
            }
            else -> other.forEachIndexed { i, s -> androidx.compose.runtime.key(i) { ToolRow(s) } }
        }
    }
}

private fun toolSummary(steps: List<ToolStep>): String {
    fun n(k: Int, one: String, many: String) = if (k == 1) "1 $one" else "$k $many"
    val parts = ArrayList<String>()
    val search = steps.count { it.kind == "web_search" }
    val fetch = steps.count { it.kind == "web_fetch" }
    val files = steps.count { it.kind in setOf("list_dir", "read_file", "search_files") }
    val writes = steps.count { it.kind == "write_file" }
    val shell = steps.count { it.kind == "shell" }
    if (search > 0) parts += n(search, "search", "searches")
    if (fetch > 0) parts += n(fetch, "page read", "pages read")
    if (files > 0) parts += n(files, "file lookup", "file lookups")
    if (writes > 0) parts += n(writes, "file written", "files written")
    if (shell > 0) parts += n(shell, "command", "commands")
    val other = steps.size - search - fetch - files - writes - shell
    if (other > 0) parts += n(other, "other step", "other steps")
    return parts.joinToString(", ")
}

private fun iconFor(kind: String): ImageVector = when (kind) {
    "web_search" -> Icons.Outlined.Search
    "web_fetch" -> Icons.Outlined.Language
    "list_dir" -> Icons.Outlined.Folder
    "read_file" -> Icons.Outlined.Description
    "search_files" -> Icons.AutoMirrored.Outlined.ManageSearch
    "write_file" -> Icons.AutoMirrored.Outlined.NoteAdd
    "shell" -> Icons.Outlined.Terminal
    else -> Icons.Outlined.Build
}

@Composable
private fun ToolRow(step: ToolStep) {
    val c = Hexa.colors
    var open by remember { mutableStateOf(false) }
    val hasResult = !step.result.isNullOrEmpty()
    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(c.surface)
            .border(1.dp, c.line, RoundedCornerShape(12.dp))
    ) {
        Row(
            Modifier
                .fillMaxWidth()
                .clickable(enabled = hasResult) { open = !open }
                .padding(start = 12.dp, end = 8.dp)
                .heightIn(min = 44.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(iconFor(step.kind), null, tint = c.inkMuted, modifier = Modifier.size(20.dp))
            Spacer(Modifier.width(10.dp))
            Text(
                step.label, style = HexaType.small, color = if (step.denied) c.inkFaint else c.ink,
                maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f),
            )
            when {
                step.running -> CircularProgressIndicator(Modifier.size(16.dp).padding(end = 4.dp), color = c.inkMuted, strokeWidth = 2.dp, trackColor = c.raised)
                step.denied -> Text("Denied", style = HexaType.caption, color = c.inkMuted, modifier = Modifier.padding(end = 6.dp))
                hasResult -> Icon(Icons.Outlined.ExpandMore, if (open) "Hide result" else "Show result", tint = c.inkMuted, modifier = Modifier.size(22.dp).rotate(if (open) 180f else 0f))
            }
        }
        AnimatedVisibility(open && hasResult, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
            Box(
                Modifier
                    .fillMaxWidth()
                    .heightIn(max = 260.dp)
                    .background(c.codeBg)
                    .verticalScroll(rememberScrollState())
                    .padding(12.dp)
            ) {
                SelectionContainer { Text(step.result ?: "", style = HexaType.code.copy(fontSize = HexaType.caption.fontSize, lineHeight = HexaType.caption.lineHeight), color = c.inkMuted) }
            }
        }
    }
}

@Composable
private fun ApprovalCard(req: ApprovalRequest, onAnswer: (Boolean) -> Unit) {
    val c = Hexa.colors
    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(c.surface)
            .border(1.dp, c.stateWaking.copy(alpha = 0.6f), RoundedCornerShape(16.dp))
            .padding(16.dp)
    ) {
        Text(req.title, style = HexaType.bodyStrong, color = c.ink)
        Spacer(Modifier.height(4.dp))
        Text("The model wants to do this on your phone.", style = HexaType.caption, color = c.inkMuted)
        Spacer(Modifier.height(12.dp))
        Box(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(c.codeBg)
                .heightIn(max = 200.dp).verticalScroll(rememberScrollState()).padding(12.dp)
        ) {
            Text(req.detail, style = HexaType.code, color = c.ink)
        }
        Spacer(Modifier.height(14.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Box(
                Modifier.weight(1f).heightIn(min = 52.dp).clip(RoundedCornerShape(16.dp))
                    .border(1.dp, c.line, RoundedCornerShape(16.dp)).clickable { onAnswer(false) },
                contentAlignment = Alignment.Center,
            ) { Text("Deny", style = HexaType.label.copy(fontWeight = FontWeight.SemiBold, fontSize = 15.sp), color = c.ink) }
            PrimaryButton("Allow", onClick = { onAnswer(true) }, modifier = Modifier.weight(1f))
        }
    }
}

/** Full-screen photo: pinch to zoom, drag to pan, double-tap to reset, back or ✕ to close. */
@Composable
private fun ImageViewer(path: String, onDismiss: () -> Unit) {
    val bmp by produceState<android.graphics.Bitmap?>(null, path) {
        value = withContext(Dispatchers.IO) { runCatching { BitmapFactory.decodeFile(path) }.getOrNull() }
    }
    var scale by remember { mutableStateOf(1f) }
    var offset by remember { mutableStateOf(androidx.compose.ui.geometry.Offset.Zero) }
    androidx.compose.ui.window.Dialog(
        onDismissRequest = onDismiss,
        properties = androidx.compose.ui.window.DialogProperties(usePlatformDefaultWidth = false),
    ) {
        Box(
            Modifier
                .fillMaxSize()
                .background(androidx.compose.ui.graphics.Color.Black)
                .pointerInput(Unit) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        scale = (scale * zoom).coerceIn(1f, 6f)
                        offset = if (scale == 1f) androidx.compose.ui.geometry.Offset.Zero else offset + pan
                    }
                }
                .pointerInput(Unit) {
                    detectTapGestures(onDoubleTap = { scale = 1f; offset = androidx.compose.ui.geometry.Offset.Zero })
                },
            contentAlignment = Alignment.Center,
        ) {
            bmp?.let { b ->
                Image(
                    b.asImageBitmap(), contentDescription = "Attached image",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize().graphicsLayer {
                        scaleX = scale; scaleY = scale; translationX = offset.x; translationY = offset.y
                    },
                )
            }
            Box(Modifier.align(Alignment.TopEnd).statusBarsPadding().padding(8.dp)) {
                HexaIconButton(Icons.Outlined.Close, "Close", onDismiss, tint = androidx.compose.ui.graphics.Color.White)
            }
        }
    }
}
