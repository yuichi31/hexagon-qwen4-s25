package org.hexagonqwen4.hexa.ui.common

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathMeasure
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.hexagonqwen4.hexa.engine.EnginePhase
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType
import kotlin.math.cos
import kotlin.math.sin

/** A tappable area that is always at least 48 dp, with a rounded ripple. */
@Composable
fun TapTarget(
    onClick: () -> Unit,
    contentDescription: String?,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    shape: androidx.compose.ui.graphics.Shape = RoundedCornerShape(12.dp),
    content: @Composable () -> Unit,
) {
    Box(
        modifier
            .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
            .clip(shape)
            .clickable(
                enabled = enabled,
                role = Role.Button,
                interactionSource = null,
                indication = ripple(),
                onClick = onClick,
            )
            .then(if (contentDescription != null) Modifier.semantics { this.contentDescription = contentDescription } else Modifier),
        contentAlignment = Alignment.Center,
    ) { content() }
}

/** 24 dp icon in a 48 dp target. The old UI's 16-18 dp glyphs were the "tiny icons" problem. */
@Composable
fun HexaIconButton(
    icon: ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    tint: Color = Hexa.colors.ink,
    iconSize: Dp = 24.dp,
) {
    TapTarget(onClick, contentDescription, modifier, enabled, CircleShape) {
        Icon(icon, contentDescription = null, tint = if (enabled) tint else tint.copy(alpha = 0.38f), modifier = Modifier.size(iconSize))
    }
}

/**
 * The Hexa mark, drawn live. Its state is the engine's state: hollow when off, a light running
 * round the edge while loading or writing, a solid core when the model is warm.
 */
@Composable
fun HexagonGlyph(phase: EnginePhase, color: Color, size: Dp, modifier: Modifier = Modifier) {
    val animated = phase == EnginePhase.Waking || phase == EnginePhase.Generating || phase == EnginePhase.Serving
    val progress = if (animated) {
        val t = rememberInfiniteTransition(label = "hex")
        val p by t.animateFloat(
            initialValue = 0f, targetValue = 1f,
            animationSpec = infiniteRepeatable(
                tween(if (phase == EnginePhase.Waking) 1400 else 1000, easing = LinearEasing),
                RepeatMode.Restart,
            ),
            label = "hexRun",
        )
        p
    } else 0f
    val dim = color.copy(alpha = 0.35f)
    Canvas(modifier.size(size)) {
        val r = this.size.minDimension / 2f * 0.86f
        val cx = this.size.width / 2f
        val cy = this.size.height / 2f
        val path = Path().apply {
            for (k in 0..5) {
                val a = Math.toRadians((60.0 * k) - 90.0)
                val x = cx + r * cos(a).toFloat()
                val y = cy + r * sin(a).toFloat()
                if (k == 0) moveTo(x, y) else lineTo(x, y)
            }
            close()
        }
        val sw = (this.size.minDimension * 0.095f).coerceAtLeast(1.5f)
        val outline = Stroke(width = sw, join = StrokeJoin.Round, cap = StrokeCap.Round)
        val solid = phase == EnginePhase.Warm || phase == EnginePhase.Generating || phase == EnginePhase.Serving
        drawPath(path, if (animated) dim else color, style = outline)
        if (animated) {
            val pm = PathMeasure().apply { setPath(path, false) }
            val len = pm.length
            val seg = Path()
            val start = progress * len
            val span = len * if (phase == EnginePhase.Waking) 0.42f else 0.30f
            val end = start + span
            if (end <= len) {
                pm.getSegment(start, end, seg, true)
            } else {
                pm.getSegment(start, len, seg, true)
                pm.getSegment(0f, end - len, seg, true)
            }
            drawPath(seg, color, style = outline)
        }
        val core = r * 0.30f
        if (solid) {
            drawCircle(color, radius = core, center = Offset(cx, cy))
        } else {
            drawCircle(color, radius = core, center = Offset(cx, cy), style = Stroke(width = sw * 0.8f))
        }
    }
}

@Composable
fun SectionLabel(text: String, modifier: Modifier = Modifier) {
    Text(text, style = HexaType.label, color = Hexa.colors.inkMuted, modifier = modifier.padding(bottom = 8.dp))
}

/** Single-choice row of options; the selected one sits on a raised pill. */
@Composable
fun <T> Segmented(
    options: List<T>,
    selected: T?,
    label: (T) -> String,
    onSelect: (T) -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    val c = Hexa.colors
    Row(
        modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(c.raised)
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        options.forEach { o ->
            val sel = o == selected
            Box(
                Modifier
                    .weight(1f)
                    .defaultMinSize(minHeight = 44.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(if (sel) c.surface else Color.Transparent)
                    .then(if (sel) Modifier.border(1.dp, c.line, RoundedCornerShape(10.dp)) else Modifier)
                    .clickable(enabled = enabled, role = Role.RadioButton) { onSelect(o) }
                    .semantics { role = Role.RadioButton },
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    label(o),
                    style = HexaType.label.copy(fontWeight = if (sel) FontWeight.SemiBold else FontWeight.Normal),
                    color = when {
                        !enabled -> c.inkFaint
                        sel -> c.ink
                        else -> c.inkMuted
                    },
                    textAlign = TextAlign.Center,
                    maxLines = 1,
                )
            }
        }
    }
}

/** A full-width row with a title, optional explanation, and a switch. The whole row toggles. */
@Composable
fun SwitchRow(
    title: String,
    checked: Boolean,
    onChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
    subtitle: String? = null,
    enabled: Boolean = true,
    trailing: (@Composable RowScope.() -> Unit)? = null,
) {
    val c = Hexa.colors
    Row(
        modifier
            .fillMaxWidth()
            .defaultMinSize(minHeight = 56.dp)
            .clip(RoundedCornerShape(12.dp))
            .clickable(enabled = enabled, role = Role.Switch) { onChange(!checked) }
            .padding(horizontal = 4.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(title, style = HexaType.body, color = if (enabled) c.ink else c.inkFaint)
            if (subtitle != null) Text(subtitle, style = HexaType.caption, color = c.inkMuted)
        }
        trailing?.invoke(this)
        Switch(
            checked = checked,
            onCheckedChange = null,
            enabled = enabled,
            colors = SwitchDefaults.colors(
                checkedThumbColor = c.bg,
                checkedTrackColor = c.stateWarm,
                checkedBorderColor = c.stateWarm,
                uncheckedThumbColor = c.inkMuted,
                uncheckedTrackColor = c.raised,
                uncheckedBorderColor = c.line,
            ),
        )
    }
}

@Composable
fun Hairline(modifier: Modifier = Modifier) {
    Box(modifier.fillMaxWidth().height(1.dp).background(Hexa.colors.line))
}

/** Rounded filled button; [danger] for destructive actions. */
@Composable
fun PrimaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    danger: Boolean = false,
    enabled: Boolean = true,
    icon: ImageVector? = null,
) {
    val c = Hexa.colors
    val bg = if (danger) c.danger else c.ink
    val fg = c.bg
    Row(
        modifier
            .defaultMinSize(minHeight = 52.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(if (enabled) bg else c.raised)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 20.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (icon != null) {
            Icon(icon, null, tint = if (enabled) fg else c.inkFaint, modifier = Modifier.size(20.dp))
            Box(Modifier.size(8.dp))
        }
        Text(text, style = HexaType.label.copy(fontWeight = FontWeight.SemiBold, fontSize = 15.sp), color = if (enabled) fg else c.inkFaint)
    }
}
