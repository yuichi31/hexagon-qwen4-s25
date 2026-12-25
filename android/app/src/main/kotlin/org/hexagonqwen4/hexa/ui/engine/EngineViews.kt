package org.hexagonqwen4.hexa.ui.engine

import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import kotlin.math.roundToInt
import androidx.compose.animation.animateContentSize
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.PowerSettingsNew
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import org.hexagonqwen4.hexa.data.IdleKill
import org.hexagonqwen4.hexa.data.LaptopPolicy
import org.hexagonqwen4.hexa.engine.EngineNotifications
import org.hexagonqwen4.hexa.engine.EnginePhase
import org.hexagonqwen4.hexa.engine.EngineUi
import org.hexagonqwen4.hexa.ui.common.Hairline
import org.hexagonqwen4.hexa.ui.common.HexagonGlyph
import org.hexagonqwen4.hexa.ui.common.PrimaryButton
import org.hexagonqwen4.hexa.ui.common.SectionLabel
import org.hexagonqwen4.hexa.ui.common.Segmented
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType
import java.util.Locale

private val Tabular = HexaType.label.copy(fontFeatureSettings = "tnum")

fun pillLabel(ui: EngineUi): String = when (ui.phase) {
    EnginePhase.Stopped -> "Engine stopped"
    EnginePhase.Off -> "Model off"
    EnginePhase.Waking -> "Waking…"
    EnginePhase.Warm -> when {
        ui.residentMb > 0 -> "Qwen4 · ${EngineNotifications.formatGb(ui.residentMb)}"
        !ui.embedded -> "Qwen4 · CLI"
        else -> "Qwen4"
    }
    EnginePhase.Generating -> if (ui.liveTokS > 0.5) String.format(Locale.US, "%.1f t/s", ui.liveTokS) else "Qwen4"
    EnginePhase.Serving -> "Laptop · ${ui.links.likelyBridge}"
}

/** The single source of truth for "is the model on?". Tap opens the engine sheet. */
@Composable
fun EnginePill(ui: EngineUi, onClick: () -> Unit, modifier: Modifier = Modifier) {
    val c = Hexa.colors
    val color = c.forPhase(ui.phase)
    val label = pillLabel(ui)
    Row(
        modifier
            .heightIn(min = 44.dp)
            .clip(RoundedCornerShape(22.dp))
            .background(c.surface)
            .border(1.dp, c.line, RoundedCornerShape(22.dp))
            .clickable(role = Role.Button, onClickLabel = "Open model controls", onClick = onClick)
            .semantics { contentDescription = "Model status: $label. Opens model controls." }
            .padding(start = 12.dp, end = 8.dp)
            .animateContentSize(),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        HexagonGlyph(ui.phase, color, 20.dp)
        Spacer(Modifier.width(8.dp))
        Text(label, style = Tabular, color = c.ink, maxLines = 1, overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis, modifier = Modifier.weight(1f, fill = false))
        Spacer(Modifier.width(2.dp))
        Icon(Icons.Outlined.ExpandMore, null, tint = c.inkMuted, modifier = Modifier.size(20.dp))
    }
}

/** Body of the model sheet: start/kill, auto-kill, context, laptop link, and live speed breakdown. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun EngineSheetContent(
    ui: EngineUi,
    idleKill: IdleKill,
    onIdleKill: (IdleKill) -> Unit,
    laptopPolicy: LaptopPolicy,
    onLaptopPolicy: (LaptopPolicy) -> Unit,
    canResetContext: Boolean,
    onStart: () -> Unit,
    onKill: () -> Unit,
    onResetContext: () -> Unit,
    onOpenSettings: () -> Unit,
    /** (decode, prefill) tokens/s of this chat's recent replies, oldest first. */
    chatSpeeds: List<Pair<Double, Double>> = emptyList(),
) {
    val c = Hexa.colors
    val st = ui.status
    Column(
        Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(start = 20.dp, end = 20.dp, bottom = 12.dp)
            .navigationBarsPadding()
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            HexagonGlyph(ui.phase, c.forPhase(ui.phase), 44.dp)
            Spacer(Modifier.width(16.dp))
            Column(Modifier.weight(1f)) {
                Text(phaseTitle(ui.phase), style = HexaType.sheetTitle, color = c.ink)
                Text(phaseDetail(ui), style = HexaType.small, color = c.inkMuted)
            }
        }
        Spacer(Modifier.height(20.dp))

        when (ui.phase) {
            EnginePhase.Stopped, EnginePhase.Off ->
                PrimaryButton("Start model", onStart, Modifier.fillMaxWidth(), icon = Icons.Outlined.PlayArrow)
            EnginePhase.Waking ->
                PrimaryButton("Loading…", {}, Modifier.fillMaxWidth(), enabled = false)
            else -> {
                PrimaryButton("Kill model", onKill, Modifier.fillMaxWidth(), danger = true, icon = Icons.Outlined.PowerSettingsNew)
                Spacer(Modifier.height(8.dp))
                Text(
                    "Frees its memory now. Sending a message loads it again.",
                    style = HexaType.caption, color = c.inkMuted, modifier = Modifier.padding(horizontal = 4.dp),
                )
            }
        }

        DeviceRow(ui.device, ui.phase)

        Spacer(Modifier.height(24.dp))
        SectionLabel("Kill automatically when idle")
        Segmented(IdleKill.entries.toList(), idleKill, { it.label }, onIdleKill)
        Text(
            "The engine also unloads itself after 5 minutes without a request.",
            style = HexaType.caption, color = c.inkFaint, modifier = Modifier.padding(top = 8.dp, start = 4.dp),
        )

        if (st.loaded) {
            Spacer(Modifier.height(24.dp))
            SectionLabel("Context")
            ContextBar(st.pos, st.maxSeq)
            Row(Modifier.fillMaxWidth().padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    String.format(Locale.US, "%s of %s tokens in memory", compact(st.pos), compact(st.maxSeq)),
                    style = HexaType.caption, color = c.inkMuted, modifier = Modifier.weight(1f),
                )
                Text(
                    "Reset context",
                    style = HexaType.label,
                    color = if (canResetContext) c.ink else c.inkFaint,
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .clickable(enabled = canResetContext, onClick = onResetContext)
                        .padding(horizontal = 10.dp, vertical = 12.dp),
                )
            }
        }

        Spacer(Modifier.height(20.dp))
        SectionLabel("Laptop link")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            val serving = ui.phase == EnginePhase.Serving
            LinkChip("USB", ui.links.usb, active = serving && ui.links.likelyBridge == "USB", detail = if (ui.links.adb) "adb" else null)
            LinkChip("Wi-Fi", ui.links.wifi, active = serving && ui.links.likelyBridge == "Wi-Fi")
            LinkChip("Bluetooth", ui.links.bluetooth, active = serving && ui.links.likelyBridge == "Bluetooth")
        }
        Spacer(Modifier.height(14.dp))
        Text("If the laptop is using the model when you send", style = HexaType.small, color = c.inkMuted, modifier = Modifier.padding(bottom = 8.dp))
        Segmented(LaptopPolicy.entries.toList(), laptopPolicy, {
            if (it == LaptopPolicy.Queue) "Wait for it" else "Interrupt it"
        }, onLaptopPolicy)

        if (chatSpeeds.size >= 2) {
            Spacer(Modifier.height(24.dp))
            SectionLabel("Speed in this chat")
            ChatSpeed(chatSpeeds)
        }

        if (st.reachable && (st.tokS > 0.05 || st.stageTotalMs > 0.5)) {
            Spacer(Modifier.height(24.dp))
            SectionLabel("Last reply")
            PerfSummary(ui)
        }

        Spacer(Modifier.height(20.dp))
        Hairline()
        Row(
            Modifier
                .fillMaxWidth()
                .heightIn(min = 56.dp)
                .clip(RoundedCornerShape(12.dp))
                .clickable(onClick = onOpenSettings)
                .padding(horizontal = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(Icons.Outlined.Tune, null, tint = c.inkMuted, modifier = Modifier.size(22.dp))
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text("Model and chat settings", style = HexaType.body, color = c.ink)
                Text("Precision, sampling, tools, instructions", style = HexaType.caption, color = c.inkMuted)
            }
        }
    }
}

/**
 * Two stat tiles (average writing and reading speed) over a sparkline of each reply's writing
 * speed, newest point in the accent. Touch and drag along the line to read any reply's figure.
 */
@Composable
private fun ChatSpeed(speeds: List<Pair<Double, Double>>) {
    val c = Hexa.colors
    val decode = speeds.map { it.first }
    val prefill = speeds.map { it.second }.filter { it > 0.05 }
    var picked by remember(speeds) { mutableStateOf<Int?>(null) }
    // Same tiles as "Last reply" below, so the two sections read as one system.
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        StatTile(String.format(java.util.Locale.US, "%.1f", decode.average()), "avg writing t/s", Modifier.weight(1f))
        if (prefill.isNotEmpty()) {
            StatTile(String.format(java.util.Locale.US, "%.0f", prefill.average()), "avg reading t/s", Modifier.weight(1f))
        }
        StatTile("${decode.size}", "replies", Modifier.weight(1f))
    }
    Spacer(Modifier.height(12.dp))
    val lo = decode.min(); val hi = decode.max()
    val line = c.inkMuted; val accent = c.stateWarm; val ring = c.surface; val guide = c.line
    androidx.compose.foundation.Canvas(
        Modifier
            .fillMaxWidth()
            .height(44.dp)
            .semantics {
                contentDescription = "Writing speed of the last ${decode.size} replies, from " +
                    String.format(java.util.Locale.US, "%.1f to %.1f tokens per second", lo, hi)
            }
            .pointerInput(speeds) {
                fun pick(x: Float) {
                    val step = size.width / (decode.size - 1).coerceAtLeast(1)
                    picked = (x / step).roundToInt().coerceIn(0, decode.lastIndex)
                }
                awaitEachGesture {
                    val down = awaitFirstDown()
                    pick(down.position.x)
                    do {
                        val ev = awaitPointerEvent()
                        ev.changes.firstOrNull()?.let { if (it.pressed) { pick(it.position.x); it.consume() } }
                    } while (ev.changes.any { it.pressed })
                }
            }
    ) {
        val pad = 6.dp.toPx()
        val span = (hi - lo).takeIf { it > 1e-6 } ?: 1.0
        val stepX = (size.width - pad * 2) / (decode.size - 1)
        fun pt(i: Int) = androidx.compose.ui.geometry.Offset(
            pad + i * stepX,
            (pad + (1 - (decode[i] - lo) / span) * (size.height - pad * 2)).toFloat().let { if (hi - lo < 1e-6) size.height / 2 else it },
        )
        val path = androidx.compose.ui.graphics.Path().apply {
            moveTo(pt(0).x, pt(0).y)
            for (i in 1..decode.lastIndex) lineTo(pt(i).x, pt(i).y)
        }
        drawPath(path, line, style = androidx.compose.ui.graphics.drawscope.Stroke(width = 2.dp.toPx(), cap = androidx.compose.ui.graphics.StrokeCap.Round, join = androidx.compose.ui.graphics.StrokeJoin.Round))
        picked?.let { i ->
            drawLine(guide, androidx.compose.ui.geometry.Offset(pt(i).x, 0f), androidx.compose.ui.geometry.Offset(pt(i).x, size.height), 1.dp.toPx())
            drawCircle(ring, 6.dp.toPx(), pt(i)); drawCircle(line, 4.dp.toPx(), pt(i))
        }
        val last = pt(decode.lastIndex)
        drawCircle(ring, 6.dp.toPx(), last)
        drawCircle(accent, 4.dp.toPx(), last)
    }
    Spacer(Modifier.height(6.dp))
    val p = picked
    Text(
        if (p != null) String.format(java.util.Locale.US, "Reply %d of %d: %.1f t/s", p + 1, decode.size, decode[p])
        else String.format(java.util.Locale.US, "Writing speed per reply, %.1f to %.1f t/s. Touch to inspect.", lo, hi),
        style = HexaType.caption, color = c.inkMuted,
    )
}

@Composable
private fun StatTile(value: String, label: String, modifier: Modifier = Modifier) {
    val c = Hexa.colors
    Column(modifier.clip(RoundedCornerShape(14.dp)).background(c.raised).padding(horizontal = 12.dp, vertical = 10.dp)) {
        Text(value, style = HexaType.title.copy(fontFeatureSettings = "tnum"), color = c.ink)
        Text(label, style = HexaType.caption, color = c.inkMuted)
    }
}

/** Heat and battery, with advice only when it matters. */
@Composable
private fun DeviceRow(d: org.hexagonqwen4.hexa.engine.DeviceHealth, phase: EnginePhase) {
    val c = Hexa.colors
    if (d.batteryPct < 0 && d.thermal == 0) return
    val loaded = phase == EnginePhase.Warm || phase == EnginePhase.Generating || phase == EnginePhase.Serving
    val advice = when {
        d.hot -> "The phone is throttling. Replies will be slower until it cools; taking off a case or pausing helps."
        d.batteryPct in 0..15 && !d.charging && loaded -> "Battery is low. Kill the model when you're done to save power."
        else -> null
    }
    Spacer(Modifier.height(16.dp))
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp))
            .background(if (advice != null) c.stateWaking.copy(alpha = 0.10f) else c.raised)
            .padding(horizontal = 14.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            val parts = buildList {
                if (d.batteryPct >= 0) add("Battery ${d.batteryPct}%" + if (d.charging) ", charging" else "")
                add(d.label)
            }
            Text(parts.joinToString(" · "), style = HexaType.small, color = c.ink)
            if (advice != null) Text(advice, style = HexaType.caption, color = c.inkMuted, modifier = Modifier.padding(top = 2.dp))
        }
    }
}

private fun phaseTitle(p: EnginePhase) = when (p) {
    EnginePhase.Stopped -> "Engine isn't running"
    EnginePhase.Off -> "Model is off"
    EnginePhase.Waking -> "Loading Qwen4"
    EnginePhase.Warm -> "Qwen4 is ready"
    EnginePhase.Generating -> "Writing a reply"
    EnginePhase.Serving -> "Serving your laptop"
}

private fun phaseDetail(ui: EngineUi): String {
    val free = if (ui.status.memAvailMb > 0) "${EngineNotifications.formatGb(ui.status.memAvailMb)} free" else ""
    return when (ui.phase) {
        EnginePhase.Stopped -> ui.error ?: "Start it to chat on this phone."
        EnginePhase.Off -> listOf("Using no model memory", free).filter { it.isNotEmpty() }.joinToString(" · ")
        EnginePhase.Waking -> "Reading the weights into memory."
        EnginePhase.Warm, EnginePhase.Generating -> listOf(
            if (ui.residentMb > 0) "Using ${EngineNotifications.formatGb(ui.residentMb)}" else if (!ui.embedded) "Running in the CLI daemon" else "",
            free,
            if (ui.status.npuReady) "NPU on" else "",
        ).filter { it.isNotEmpty() }.joinToString(" · ")
        EnginePhase.Serving -> "A request came in over ${ui.links.likelyBridge}."
    }
}

private fun compact(n: Int): String = when {
    n >= 1000 -> String.format(Locale.US, if (n >= 100_000) "%.0fK" else "%.1fK", n / 1000.0)
    else -> n.toString()
}

@Composable
private fun ContextBar(pos: Int, max: Int) {
    val c = Hexa.colors
    val frac = (pos.toFloat() / max.coerceAtLeast(1)).coerceIn(0f, 1f)
    Box(Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)).background(c.raised)) {
        Box(
            Modifier.fillMaxWidth(frac.coerceAtLeast(if (pos > 0) 0.01f else 0f)).height(8.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(if (frac > 0.85f) c.stateWaking else c.inkMuted)
        )
    }
}

@Composable
private fun LinkChip(name: String, up: Boolean, active: Boolean, detail: String? = null) {
    val c = Hexa.colors
    val dot = when {
        active -> c.stateLaptop
        up -> c.ink
        else -> c.inkFaint
    }
    Row(
        Modifier
            .heightIn(min = 36.dp)
            .clip(RoundedCornerShape(18.dp))
            .background(if (active) c.stateLaptop.copy(alpha = 0.14f) else c.raised)
            .border(1.dp, if (active) c.stateLaptop.copy(alpha = 0.6f) else c.line, RoundedCornerShape(18.dp))
            .padding(horizontal = 12.dp)
            .semantics { contentDescription = "$name ${if (up) "connected" else "not connected"}" },
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.size(8.dp).clip(CircleShape).background(dot))
        Spacer(Modifier.width(8.dp))
        Text(name, style = HexaType.label, color = if (up) c.ink else c.inkFaint)
        if (detail != null && up) {
            Spacer(Modifier.width(6.dp))
            Text(detail, style = HexaType.caption, color = c.inkMuted)
        }
    }
}

private data class Stage(val name: String, val ms: Double, val color: Color)

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PerfSummary(ui: EngineUi) {
    val c = Hexa.colors
    val st = ui.status
    val stats = buildList {
        if (st.tokS > 0.05) add(String.format(Locale.US, "%.1f", st.tokS) to "tokens / s")
        if (st.dflash2Ready && st.dflash2AcceptPct > 0) add(String.format(Locale.US, "%.0f%%", st.dflash2AcceptPct) to "draft accepted")
        if (st.kEff > 0) add(String.format(Locale.US, "%.1f", st.kEff) to "experts / token")
    }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        stats.forEach { (v, l) ->
            Column(
                Modifier.weight(1f).clip(RoundedCornerShape(14.dp)).background(c.raised).padding(horizontal = 12.dp, vertical = 10.dp)
            ) {
                Text(v, style = HexaType.title.copy(fontFeatureSettings = "tnum"), color = c.ink)
                Text(l, style = HexaType.caption, color = c.inkMuted)
            }
        }
    }
    val dark = c.isDark
    fun hue(d: Long, l: Long) = Color(if (dark) d else l)
    val stages = listOf(
        Stage("Dense", st.denseMs, hue(0xFF8EA7D6, 0xFF3D5FA8)),
        Stage("Experts on CPU", st.moeT2cMs, hue(0xFFD6A58E, 0xFFA2552F)),
        Stage("Experts on NPU", st.moeNpuMs, hue(0xFF86D3AE, 0xFF1F8A5A)),
        Stage("Storage wait", st.moeIowMs, hue(0xFFCBC27A, 0xFF8A7F17)),
        Stage("Output head", st.lmHeadMs, hue(0xFFB69BD6, 0xFF6B45A8)),
        Stage("Draft", st.draftMs, hue(0xFFD68EB0, 0xFFA83D6E)),
        Stage("Other", st.otherMs, c.inkFaint),
    ).filter { it.ms > 0.05 }
    val total = stages.sumOf { it.ms }
    if (total <= 0.5) return
    Spacer(Modifier.height(14.dp))
    Text(
        String.format(Locale.US, "Where each token's %.0f ms goes", total),
        style = HexaType.small, color = c.inkMuted, modifier = Modifier.padding(bottom = 8.dp),
    )
    Row(Modifier.fillMaxWidth().height(12.dp).clip(RoundedCornerShape(6.dp))) {
        stages.forEach { s ->
            Box(Modifier.weight((s.ms / total).toFloat().coerceAtLeast(0.005f)).height(12.dp).background(s.color))
        }
    }
    Spacer(Modifier.height(10.dp))
    FlowRow(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        stages.forEach { s ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(8.dp).clip(CircleShape).background(s.color))
                Spacer(Modifier.width(6.dp))
                Text(
                    String.format(Locale.US, "%s %.1f", s.name, s.ms),
                    style = HexaType.caption.copy(fontFeatureSettings = "tnum", fontWeight = FontWeight.Normal),
                    color = c.inkMuted,
                )
            }
        }
    }
}
