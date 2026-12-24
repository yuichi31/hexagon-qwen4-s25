package org.hexagonqwen4.hexa

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.input.rememberTextFieldState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import com.android.tools.screenshot.PreviewTest
import org.hexagonqwen4.hexa.chat.ApprovalRequest
import org.hexagonqwen4.hexa.chat.Attachment
import org.hexagonqwen4.hexa.chat.ChatMessage
import org.hexagonqwen4.hexa.chat.LivePhase
import org.hexagonqwen4.hexa.chat.LiveTurn
import org.hexagonqwen4.hexa.chat.SessionRow
import org.hexagonqwen4.hexa.chat.ToolStep
import org.hexagonqwen4.hexa.data.EngineStatus
import org.hexagonqwen4.hexa.data.IdleKill
import org.hexagonqwen4.hexa.data.LaptopPolicy
import org.hexagonqwen4.hexa.data.Reasoning
import org.hexagonqwen4.hexa.data.Sampling
import org.hexagonqwen4.hexa.data.ThemeMode
import org.hexagonqwen4.hexa.engine.EnginePhase
import org.hexagonqwen4.hexa.engine.EngineUi
import org.hexagonqwen4.hexa.engine.Links
import org.hexagonqwen4.hexa.ui.chat.Composer
import org.hexagonqwen4.hexa.ui.chat.EmptyState
import org.hexagonqwen4.hexa.ui.chat.MessageList
import org.hexagonqwen4.hexa.ui.chat.TopBar
import org.hexagonqwen4.hexa.ui.drawer.ConversationDrawer
import org.hexagonqwen4.hexa.ui.engine.EngineSheetContent
import org.hexagonqwen4.hexa.ui.settings.SettingsSheetContent
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaTheme

/**
 * Review renders of the main surfaces with realistic data (layoutlib, no device needed).
 * ./gradlew updateDebugScreenshotTest writes PNGs to app/src/screenshotTestDebug/reference.
 */

@Composable
private fun Shot(dark: Boolean = true, content: @Composable () -> Unit) {
    HexaTheme(if (dark) ThemeMode.Dark else ThemeMode.Light) {
        Box(Modifier.fillMaxSize().background(Hexa.colors.bg)) { content() }
    }
}

private val warm = EngineUi(
    phase = EnginePhase.Warm,
    status = EngineStatus(reachable = true, loaded = true, pos = 4210, maxSeq = 131072, memAvailMb = 3300, npuReady = true,
        tokS = 12.5, dflash2Ready = true, dflash2AcceptPct = 62.9, kEff = 6.96,
        denseMs = 27.99, moeT2cMs = 26.19, moeNpuMs = 0.86, moeIowMs = 4.09, lmHeadMs = 5.61, draftMs = 9.89, otherMs = 3.2),
    residentMb = 4300, links = Links(usb = true, adb = true, wifi = true),
)

private val messages = listOf(
    ChatMessage(1, true, "Compare the v1.6 and v1.7 decode speeds and tell me what to optimise next."),
    ChatMessage(
        2, false,
        """
        ## Short version
        v1.7 is **about 2× faster** on `turn 1`, mostly from fixing the DFlash2 tap mode and the odd-`B` dense double read.

        | Build | turn 1 tok/s | Draft accept |
        |:------|------:|------:|
        | v1.6 | 6.4 | 37% |
        | v1.7 CLI | 12.5 | 63% |

        Next, in order of payoff:
        1. **Dense layers** take 35% of each token.
        2. CPU experts take another 33%.
        3. The draft model is 12%.

        ```c
        // pad pairs so odd B reads the weights once
        int n_pairs = (B + 1) / 2;
        ```
        """.trimIndent(),
        think = "The user wants a comparison. v1.6 turn1 was 6.29–6.52 tok/s, v1.7 CLI cool sweep 11.68/12.51...",
        thinkMs = 4200,
        tools = listOf(ToolStep("Read file: HANDOFF_CHECKPOINT_V1_7.md", "read_file", result = "# Handoff Document…")),
        tokS = 12.5, prefillTokS = 54.0,
    ),
    ChatMessage(3, true, "Nice. Can the dense part move to the NPU?"),
)

private const val W = 411
private const val H = 891

@PreviewTest @Preview(name = "01_chat_dark", widthDp = W, heightDp = H)
@Composable fun ChatDark() = Shot { Screen(warm, messages, null, generating = false) }

@PreviewTest @Preview(name = "02_chat_light", widthDp = W, heightDp = H)
@Composable fun ChatLight() = Shot(dark = false) { Screen(warm, messages, null, generating = false) }

@PreviewTest @Preview(name = "03_streaming_thinking", widthDp = W, heightDp = H)
@Composable fun StreamingThinking() = Shot {
    val live = LiveTurn(
        id = 4, sessionId = "s", think = "Dense is hc, la_proj, la_state, fa_proj, fa_attn. HVX vrmpy for B=2..6 could help, but VTCM limits…\nThe skeleton clamps B <= 6 so M=6 is the ceiling.\nI should mention the HMX path is gated for B < 16.",
        thinkStartMs = 1, thinkEndMs = 0, phase = LivePhase.Thinking, liveTokS = 10.6,
    )
    Screen(warm.copy(phase = EnginePhase.Generating, liveTokS = 10.6), messages.take(1), live, generating = true)
}

@PreviewTest @Preview(name = "04_streaming_text", widthDp = W, heightDp = H)
@Composable fun StreamingText() = Shot {
    val live = LiveTurn(
        id = 4, sessionId = "s", think = "…", thinkStartMs = 1, thinkEndMs = 4001,
        text = "Partly. The **HVX path** can take `B = 2..6` today, but the HMX kernel still gates out anything below 16 rows, so for decode you would", phase = LivePhase.Writing,
    )
    Screen(warm.copy(phase = EnginePhase.Generating, liveTokS = 11.2), messages.take(1), live, generating = true)
}

@PreviewTest @Preview(name = "05_approval", widthDp = W, heightDp = H)
@Composable fun Approval() = Shot {
    val live = LiveTurn(
        id = 4, sessionId = "s",
        tools = listOf(ToolStep("Shell command: dumpsys battery", "shell", result = "level: 82")),
        approval = ApprovalRequest("Approve shell command", "settings put system screen_off_timeout 600000"),
        phase = LivePhase.Approval,
    )
    Screen(warm.copy(phase = EnginePhase.Generating), messages.take(1), live, generating = true)
}

@PreviewTest @Preview(name = "06_empty_off", widthDp = W, heightDp = H)
@Composable fun EmptyOff() = Shot {
    Screen(EngineUi(phase = EnginePhase.Off, status = EngineStatus(reachable = true, memAvailMb = 7900)), emptyList(), null, false)
}

@PreviewTest @Preview(name = "07_waking", widthDp = W, heightDp = H)
@Composable fun Waking() = Shot {
    val live = LiveTurn(id = 2, sessionId = "s", phase = LivePhase.Waking)
    Screen(EngineUi(phase = EnginePhase.Waking, status = EngineStatus(reachable = true)), messages.take(1), live, true)
}

@PreviewTest @Preview(name = "08_laptop", widthDp = W, heightDp = H)
@Composable fun Laptop() = Shot {
    Screen(warm.copy(phase = EnginePhase.Serving), messages, null, false, attachment = Attachment.Doc("notes.md", "x", 18_000))
}

@PreviewTest @Preview(name = "09_engine_sheet", widthDp = W, heightDp = 1100)
@Composable fun EngineSheet() = Shot {
    Column(Modifier.fillMaxSize().padding(top = 40.dp).clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Hexa.colors.surface).padding(top = 24.dp)) {
        EngineSheetContent(warm, IdleKill.FiveMin, {}, LaptopPolicy.Queue, {}, true, {}, {}, {}, {})
    }
}

@PreviewTest @Preview(name = "10_engine_sheet_off", widthDp = W, heightDp = H)
@Composable fun EngineSheetOff() = Shot {
    Column(Modifier.fillMaxSize().padding(top = 200.dp).clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Hexa.colors.surface).padding(top = 24.dp)) {
        EngineSheetContent(EngineUi(phase = EnginePhase.Off, status = EngineStatus(reachable = true, memAvailMb = 7900)), IdleKill.ScreenOff, {}, LaptopPolicy.Preempt, {}, false, {}, {}, {}, {})
    }
}

@PreviewTest @Preview(name = "11_settings", widthDp = W, heightDp = 1200)
@Composable fun SettingsSheet() = Shot {
    Column(Modifier.fillMaxSize().padding(top = 40.dp).clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Hexa.colors.surface).padding(top = 24.dp)) {
        SettingsSheetContent(warm, false, Sampling.Balanced, {}, true, {}, true, {}, false, {}, ThemeMode.Dark, {}, "off", 2, {}, {}, {}, {})
    }
}

@PreviewTest @Preview(name = "12_drawer", widthDp = W, heightDp = H)
@Composable fun Drawer() = Shot {
    val now = 1_798_100_000_000L
    val rows = listOf(
        SessionRow("a", "v1.7 decode comparison", now - 60_000, false, true),
        SessionRow("b", "Packing list for Chengdu", now - 3_600_000, false, true),
        SessionRow("c", "Weather trading notes", now - 86_400_000 - 1000, false, false),
        SessionRow("d", "Explain DeltaNet state", now - 4 * 86_400_000L, false, true),
        SessionRow("e", "Old draft", now - 40 * 86_400_000L, true, false),
    )
    ConversationDrawer(rows, "a", {}, {}, {}, { _, _ -> }, {}, {}, {})
}

@Composable
private fun Screen(engine: EngineUi, msgs: List<ChatMessage>, live: LiveTurn?, generating: Boolean, attachment: Attachment? = null) {
    val list = rememberLazyListState()
    val follow = remember { mutableStateOf(false) }
    val input = rememberTextFieldState()
    Column(Modifier.fillMaxSize()) {
        TopBar(engine, {}, {}, {}, newChatEnabled = msgs.isNotEmpty())
        Box(Modifier.weight(1f).fillMaxWidth()) {
            if (msgs.isEmpty() && live == null) EmptyState(engine) {}
            else MessageList(list, follow, msgs, live, generating, {}, {}, {})
        }
        Composer(
            input = input, generating = generating, attachment = attachment, attachmentLoading = false,
            reasoning = if (generating) Reasoning.High else Reasoning.Off, onReasoning = {},
            laptopBusy = engine.phase == EnginePhase.Serving, laptopPolicy = LaptopPolicy.Queue, onLaptopPolicy = {},
            placeholder = if (engine.phase == EnginePhase.Off) "Message, wakes the model" else "Message Qwen4",
            onAttach = {}, onClearAttachment = {}, onSend = {}, onStop = {},
            focusRequester = remember { FocusRequester() },
        )
    }
}
