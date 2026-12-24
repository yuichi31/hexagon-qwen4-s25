package org.hexagonqwen4.hexa.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import org.hexagonqwen4.hexa.data.ThemeMode
import org.hexagonqwen4.hexa.engine.EnginePhase

/**
 * Obsidian: a near-monochrome, cool-glass palette. Colour is reserved for one job, telling you what
 * the engine is doing (off, waking, warm, serving the laptop), so the chat itself stays quiet.
 */
@Immutable
data class HexaColors(
    val isDark: Boolean,
    val bg: Color,
    val surface: Color,
    val raised: Color,
    val line: Color,
    val ink: Color,
    val inkMuted: Color,
    val inkFaint: Color,
    val userBubble: Color,
    val codeBg: Color,
    val link: Color,
    val danger: Color,
    val stateOff: Color,
    val stateWaking: Color,
    val stateWarm: Color,
    val stateLaptop: Color,
    val scrim: Color,
) {
    fun forPhase(p: EnginePhase): Color = when (p) {
        EnginePhase.Stopped, EnginePhase.Off -> stateOff
        EnginePhase.Waking -> stateWaking
        EnginePhase.Warm, EnginePhase.Generating -> stateWarm
        EnginePhase.Serving -> stateLaptop
    }
}

val ObsidianDark = HexaColors(
    isDark = true,
    bg = Color(0xFF0C0F14),
    surface = Color(0xFF141922),
    raised = Color(0xFF1B212C),
    line = Color(0xFF262E3B),
    ink = Color(0xFFE6EAF0),
    inkMuted = Color(0xFF9AA3B2),
    inkFaint = Color(0xFF636C7C),
    userBubble = Color(0xFF1F2734),
    codeBg = Color(0xFF111620),
    link = Color(0xFF9DB9F7),
    danger = Color(0xFFF2756A),
    stateOff = Color(0xFF6E7787),
    stateWaking = Color(0xFFE6AE4E),
    stateWarm = Color(0xFF52C892),
    stateLaptop = Color(0xFF63A2F7),
    scrim = Color(0xB3000000),
)

val ObsidianLight = HexaColors(
    isDark = false,
    bg = Color(0xFFF7F8FA),
    surface = Color(0xFFFFFFFF),
    raised = Color(0xFFEDF0F4),
    line = Color(0xFFDCE1E8),
    ink = Color(0xFF12161D),
    inkMuted = Color(0xFF576170),
    inkFaint = Color(0xFF8C95A3),
    userBubble = Color(0xFFE6EBF2),
    codeBg = Color(0xFFF0F2F6),
    link = Color(0xFF2B5FC9),
    danger = Color(0xFFC8372D),
    stateOff = Color(0xFF8C95A3),
    stateWaking = Color(0xFFB47A10),
    stateWarm = Color(0xFF1E9A61),
    stateLaptop = Color(0xFF2E6CD8),
    scrim = Color(0x66000000),
)

val LocalHexaColors = staticCompositionLocalOf { ObsidianDark }

object Hexa {
    val colors: HexaColors @Composable get() = LocalHexaColors.current
}

object HexaType {
    val body = TextStyle(fontSize = 16.sp, lineHeight = 25.sp, letterSpacing = 0.005.em)
    val bodyStrong = body.copy(fontWeight = FontWeight.SemiBold)
    val small = TextStyle(fontSize = 14.sp, lineHeight = 20.sp)
    val label = TextStyle(fontSize = 13.sp, lineHeight = 18.sp, fontWeight = FontWeight.Medium)
    val caption = TextStyle(fontSize = 12.sp, lineHeight = 16.sp)
    val title = TextStyle(fontSize = 17.sp, lineHeight = 22.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.01).em)
    val sheetTitle = TextStyle(fontSize = 22.sp, lineHeight = 28.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.015).em)
    val code = TextStyle(fontFamily = FontFamily.Monospace, fontSize = 13.5.sp, lineHeight = 20.sp)
    val h1 = TextStyle(fontSize = 22.sp, lineHeight = 29.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.015).em)
    val h2 = TextStyle(fontSize = 19.sp, lineHeight = 26.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.01).em)
    val h3 = TextStyle(fontSize = 17.sp, lineHeight = 24.sp, fontWeight = FontWeight.SemiBold)
}

@Composable
fun HexaTheme(mode: ThemeMode, content: @Composable () -> Unit) {
    val dark = when (mode) {
        ThemeMode.Dark -> true
        ThemeMode.Light -> false
        ThemeMode.System -> isSystemInDarkTheme()
    }
    val c = if (dark) ObsidianDark else ObsidianLight
    val scheme = if (dark) {
        darkColorScheme(
            primary = c.ink, onPrimary = c.bg,
            secondary = c.inkMuted, onSecondary = c.bg,
            tertiary = c.stateWarm,
            background = c.bg, onBackground = c.ink,
            surface = c.surface, onSurface = c.ink,
            surfaceVariant = c.raised, onSurfaceVariant = c.inkMuted,
            surfaceContainerLowest = c.bg, surfaceContainerLow = c.surface,
            surfaceContainer = c.surface, surfaceContainerHigh = c.raised, surfaceContainerHighest = c.raised,
            outline = c.line, outlineVariant = c.line,
            error = c.danger, onError = c.bg,
            scrim = c.scrim,
        )
    } else {
        lightColorScheme(
            primary = c.ink, onPrimary = c.bg,
            secondary = c.inkMuted, onSecondary = c.bg,
            tertiary = c.stateWarm,
            background = c.bg, onBackground = c.ink,
            surface = c.surface, onSurface = c.ink,
            surfaceVariant = c.raised, onSurfaceVariant = c.inkMuted,
            surfaceContainerLowest = c.surface, surfaceContainerLow = c.bg,
            surfaceContainer = c.surface, surfaceContainerHigh = c.surface, surfaceContainerHighest = c.raised,
            outline = c.line, outlineVariant = c.line,
            error = c.danger, onError = c.surface,
            scrim = c.scrim,
        )
    }
    val base = Typography()
    val typography = base.copy(
        bodyLarge = HexaType.body,
        bodyMedium = HexaType.small,
        bodySmall = HexaType.caption,
        labelLarge = HexaType.label.copy(fontSize = 14.sp),
        labelMedium = HexaType.label,
        titleMedium = HexaType.title,
        titleLarge = HexaType.sheetTitle,
    )
    androidx.compose.runtime.CompositionLocalProvider(LocalHexaColors provides c) {
        MaterialTheme(colorScheme = scheme, typography = typography, content = content)
    }
}
