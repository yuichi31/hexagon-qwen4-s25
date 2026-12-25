package org.hexagonqwen4.hexa

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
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
import org.hexagonqwen4.hexa.ui.chat.MessageActions
import org.hexagonqwen4.hexa.ui.chat.AttachActions
import org.hexagonqwen4.hexa.ui.chat.VoiceUi
import org.hexagonqwen4.hexa.ui.chat.WhatsNewContent
import org.hexagonqwen4.hexa.ui.chat.Composer
import org.hexagonqwen4.hexa.ui.chat.EmptyState
import org.hexagonqwen4.hexa.ui.chat.MessageList
import org.hexagonqwen4.hexa.ui.chat.TopBar
import org.hexagonqwen4.hexa.ui.drawer.ConversationDrawer
import org.hexagonqwen4.hexa.ui.engine.EngineSheetContent
import org.hexagonqwen4.hexa.ui.settings.SettingsSheetContent
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaTheme
import org.hexagonqwen4.hexa.skills.PlanParser
import org.hexagonqwen4.hexa.skills.Skill
import org.hexagonqwen4.hexa.ui.markdown.LocalHtmlPreview
import org.hexagonqwen4.hexa.ui.skills.SkillsSheetContent
import androidx.compose.runtime.CompositionLocalProvider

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

@PreviewTest @Preview(name = "09_engine_sheet", widthDp = W, heightDp = 1350)
@Composable fun EngineSheet() = Shot {
    Column(Modifier.fillMaxSize().padding(top = 40.dp).clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Hexa.colors.surface).padding(top = 24.dp)) {
        EngineSheetContent(warm, IdleKill.FiveMin, {}, LaptopPolicy.Queue, {}, true, {}, {}, {}, {},
            chatSpeeds = listOf(10.2, 10.6, 9.8, 10.9, 11.2, 10.4, 10.7, 10.1, 10.8, 10.6).map { it to 53.0 + it })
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
        SessionRow("p", "Trip plan: Ljubljana and Split", now - 9 * 86_400_000L, false, false, pinned = true),
        SessionRow("a", "v1.7 decode comparison", now - 60_000, false, true),
        SessionRow("b", "Packing list for Chengdu", now - 3_600_000, false, true),
        SessionRow("c", "Weather trading notes", now - 86_400_000 - 1000, false, false),
        SessionRow("d", "Explain DeltaNet state", now - 4 * 86_400_000L, false, true),
        SessionRow("e", "Old draft", now - 40 * 86_400_000L, true, false),
    )
    ConversationDrawer(rows, "a", {}, {}, {}, { _, _ -> }, {}, {}, {})
}

private val researchReply = ChatMessage(
    5, false,
    """
    **Answer:** Sodium-ion cells are cheaper per kWh at the pack level than LFP in some 2026 grid deployments, but not yet for cars [1][3].

    ## Findings
    | Chemistry | Pack cost | Energy density |
    |:--|--:|--:|
    | LFP | lower-mid | 160-200 Wh/kg |
    | Sodium-ion | lowest | 120-160 Wh/kg |

    ## Sources
    1. Battery price survey - BNEF, Dec 2026 - https://example.org/survey
    2. Sodium-ion outlook - IEA, Oct 2026 - https://example.org/iea
    """.trimIndent(),
    tools = listOf(
        ToolStep("Using skill: Deep research", "skill:deep-research"),
        ToolStep("Web search: sodium-ion pack cost 2026", "web_search", result = "…"),
        ToolStep("Web search: LFP vs sodium-ion grid storage", "web_search", result = "…"),
        ToolStep("Fetch page: example.org/survey", "web_fetch", result = "…"),
        ToolStep("Fetch page: example.org/iea", "web_fetch", result = "…"),
    ),
    plan = PlanParser.parse("[x] Search recent cost data\n[x] Read the two best sources\n[x] Compare chemistries\n[x] Write the report"),
    loadedSkill = "deep-research", tokS = 11.8, prefillTokS = 51.0,
)

@PreviewTest @Preview(name = "13_empty_skills", widthDp = W, heightDp = H)
@Composable fun EmptySkills() = Shot { Screen(warm, emptyList(), null, false) }

@PreviewTest @Preview(name = "14_research_live", widthDp = W, heightDp = H)
@Composable fun ResearchLive() = Shot {
    val live = LiveTurn(
        id = 9, sessionId = "s",
        tools = listOf(
            ToolStep("Using skill: Deep research", "skill:deep-research"),
            ToolStep("Web search: sodium-ion pack cost 2026", "web_search", result = "…"),
            ToolStep("Fetch page: example.org/survey", "web_fetch", running = true),
        ),
        plan = PlanParser.parse("[x] Search recent cost data\n[>] Read the two best sources\n[ ] Compare chemistries\n[ ] Write the report"),
        phase = LivePhase.Tool("Fetch page"),
    )
    Screen(warm.copy(phase = EnginePhase.Generating), listOf(ChatMessage(8, true, "Is sodium-ion cheaper than LFP yet?", skillId = "deep-research")), live, true,
        activeSkill = demoSkills[0], placeholder = "What should I research?")
}

@PreviewTest @Preview(name = "15_research_done", widthDp = W, heightDp = H)
@Composable fun ResearchDone() = Shot {
    Screen(warm, listOf(ChatMessage(8, true, "Is sodium-ion cheaper than LFP yet?", skillId = "deep-research"), researchReply), null, false,
        activeSkill = demoSkills[0], placeholder = "What should I research?")
}

@PreviewTest @Preview(name = "16_slash", widthDp = W, heightDp = H)
@Composable fun Slash() = Shot { Screen(warm, emptyList(), null, false, typed = "/") }

@PreviewTest @Preview(name = "17_skills_sheet", widthDp = W, heightDp = H)
@Composable fun SkillsSheet() = Shot {
    Column(Modifier.fillMaxSize().padding(top = 160.dp).clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Hexa.colors.surface).padding(top = 24.dp)) {
        SkillsSheetContent(demoSkills, demoSkills[2], {}, {})
    }
}

@PreviewTest @Preview(name = "18_design_mockup", widthDp = W, heightDp = H)
@Composable fun DesignMockup() = Shot {
    CompositionLocalProvider(LocalHtmlPreview provides { _, _ -> }) {
        val reply = ChatMessage(11, false, "Here's a tighter sign-in screen. One field per step, and the primary action always says what happens next.\n\n```html\n<main style=\"max-width:420px;margin:auto;padding:24px\">\n  <h1>Sign in</h1>\n  <button>Continue</button>\n</main>\n```", loadedSkill = "design")
        Screen(warm, listOf(ChatMessage(10, true, "Mock up a simpler sign-in screen", skillId = "design"), reply), null, false,
            activeSkill = demoSkills[2], placeholder = "Describe the screen, flow or copy")
    }
}

@PreviewTest @Preview(name = "19_voice_listening", widthDp = W, heightDp = H)
@Composable fun VoiceListening() = Shot {
    Screen(warm, messages.take(2), null, false, typed = "What's the fastest way from Ljubljana to Bled", listening = true)
}

@PreviewTest @Preview(name = "20_whats_new", widthDp = W, heightDp = 1250)
@Composable fun WhatsNewSheet() = Shot {
    Column(Modifier.fillMaxSize().padding(top = 40.dp).clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Hexa.colors.surface).padding(top = 24.dp)) {
        WhatsNewContent {}
    }
}

private val mathReply = ChatMessage(
    21, false,
    """
    Use the quadratic formula. For ${'$'}ax^2 + bx + c = 0${'$'} with ${'$'}a \ne 0${'$'}:

    ${'$'}${'$'}x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}${'$'}${'$'}

    Here ${'$'}a = 2${'$'}, ${'$'}b = -3${'$'} and ${'$'}c = 1${'$'}, so the discriminant is ${'$'}9 - 8 = 1${'$'} and the roots are ${'$'}x = 1${'$'} and ${'$'}x = \frac{1}{2}${'$'}. That costs nothing, unlike the ${'$'}5 calculator app.

    For the area under ${'$'}f(x) = x^2${'$'} from 0 to 1:

    \[
    \int_0^1 x^2\,dx = \frac{1}{3}
    \]

    Next, the sum ${'$'}\sum_{i=1}^{n} i${'$'} works out to
    """.trimIndent(),
    stopped = true, tokS = 10.9, prefillTokS = 52.0, tokens = 212,
)

@PreviewTest @Preview(name = "21_math_continue", widthDp = W, heightDp = H)
@Composable fun MathContinue() = Shot {
    Screen(warm, listOf(ChatMessage(20, true, "Solve 2x² − 3x + 1 = 0 and show the formula"), mathReply), null, false)
}

@PreviewTest @Preview(name = "22_drawer_search", widthDp = W, heightDp = H)
@Composable fun DrawerSearch() = Shot {
    val now = 1_798_100_000_000L
    val rows = listOf(
        SessionRow("a", "Battery notes", now - 60_000, false, true),
        SessionRow("b", "Packing list for Chengdu", now - 3_600_000, false, true),
        SessionRow("c", "Weather trading notes", now - 86_400_000 - 1000, false, false),
    )
    val hits = listOf(
        org.hexagonqwen4.hexa.chat.ChatText.findIn("b", "Packing list for Chengdu", listOf("Bring a power bank and a universal battery adapter for the hotel."), "battery")!!,
        org.hexagonqwen4.hexa.chat.ChatText.findIn("c", "Weather trading notes", listOf("Cold snaps raise demand, so battery storage arbitrage widens in the evening peak."), "battery")!!,
    )
    ConversationDrawer(rows, "a", {}, {}, {}, { _, _ -> }, {}, {}, {}, searchHits = hits, initialQuery = "battery")
}

@PreviewTest @Preview(name = "23_text_larger", widthDp = W, heightDp = H)
@Composable fun TextLarger() = Shot {
    val d = androidx.compose.ui.platform.LocalDensity.current
    CompositionLocalProvider(androidx.compose.ui.platform.LocalDensity provides androidx.compose.ui.unit.Density(d.density, d.fontScale * 1.25f)) {
        Screen(warm, messages, null, false)
    }
}

@PreviewTest @Preview(name = "26_busy_elsewhere", widthDp = W, heightDp = H)
@Composable fun BusyElsewhere() = Shot {
    Screen(warm.copy(phase = EnginePhase.Generating, liveTokS = 10.8), emptyList(), null, true, busyElsewhere = "Weather trading notes")
}

@PreviewTest @Preview(name = "24_wide", widthDp = 1000, heightDp = 760)
@Composable fun Wide() = Shot { Screen(warm, messages, null, false) }

@PreviewTest @Preview(name = "25_light_research", widthDp = W, heightDp = H)
@Composable fun LightResearch() = Shot(dark = false) {
    Screen(warm, listOf(ChatMessage(8, true, "Is sodium-ion cheaper than LFP yet?", skillId = "deep-research"), researchReply), null, false,
        activeSkill = demoSkills[0], placeholder = "What should I research?")
}

private val demoSkills = listOf(
    Skill("deep-research", "Deep research", "Researches a question across several sources and writes a cited report.", "research", "x", maxRounds = 16, builtIn = true),
    Skill("socratic-tutor", "Socratic tutor", "Teaches a topic to real mastery by asking you questions one at a time.", "tutor", "x", builtIn = true),
    Skill("design", "Design", "Critiques or designs screens, flows and copy from the end user's point of view.", "design", "x", builtIn = true),
    Skill("writing-editor", "Writing editor", "Tightens and polishes drafts, emails and cover letters.", "edit", "x", builtIn = true),
    Skill("travel-kit", "Offline travel kit", "Itineraries, packing lists, phrasebooks and jet lag help, offline.", "travel", "x", builtIn = true),
)

@Composable
private fun Screen(
    engine: EngineUi,
    msgs: List<ChatMessage>,
    live: LiveTurn?,
    generating: Boolean,
    attachment: Attachment? = null,
    activeSkill: Skill? = null,
    typed: String = "",
    placeholder: String? = null,
    voice: Boolean = true,
    listening: Boolean = false,
    busyElsewhere: String? = null,
) {
    val list = rememberLazyListState()
    val follow = remember { mutableStateOf(false) }
    val input = rememberTextFieldState(typed)
    Column(Modifier.fillMaxSize()) {
        TopBar(engine, {}, {}, {}, newChatEnabled = msgs.isNotEmpty())
        Box(Modifier.weight(1f).fillMaxWidth()) {
            if (msgs.isEmpty() && live == null) EmptyState(engine, {}, if (activeSkill == null) demoSkills else emptyList(), {})
            else MessageList(list, follow, msgs, live, generating, {}, MessageActions(), speaking = null)
        }
        Composer(
            input = input, generating = generating, attachment = attachment, attachmentLoading = false,
            reasoning = if (generating) Reasoning.High else Reasoning.Off, onReasoning = {},
            laptopBusy = engine.phase == EnginePhase.Serving, laptopPolicy = LaptopPolicy.Queue, onLaptopPolicy = {},
            placeholder = placeholder ?: "Message Qwen4",
            attach = AttachActions(), onClearAttachment = {}, onSend = {}, onStop = {},
            focusRequester = remember { FocusRequester() },
            activeSkill = activeSkill, skills = demoSkills,
            voice = VoiceUi(available = voice, listening = listening, level = 0.6f),
            busyElsewhere = busyElsewhere,
            modifier = Modifier.align(androidx.compose.ui.Alignment.CenterHorizontally).widthIn(max = 800.dp),
        )
    }
}
