package org.hexagonqwen4.hexa.ui.chat

import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.input.TextFieldState
import androidx.compose.foundation.text.input.clearText
import androidx.compose.foundation.text.input.rememberTextFieldState
import androidx.compose.foundation.text.input.setTextAndPlaceCursorAtEnd
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.EditNote
import androidx.compose.material.icons.outlined.KeyboardArrowDown
import androidx.compose.material.icons.outlined.Menu
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.BottomSheetDefaults
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberDrawerState
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.platform.LocalView
import android.view.HapticFeedbackConstants
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.FlowPreview
import org.hexagonqwen4.hexa.chat.ChatMessage
import org.hexagonqwen4.hexa.chat.ChatViewModel
import org.hexagonqwen4.hexa.chat.LiveTurn
import org.hexagonqwen4.hexa.chat.SessionRow
import org.hexagonqwen4.hexa.chat.UiEvent
import org.hexagonqwen4.hexa.engine.EnginePhase
import org.hexagonqwen4.hexa.engine.EngineUi
import org.hexagonqwen4.hexa.ui.common.HexaIconButton
import org.hexagonqwen4.hexa.ui.common.HexagonGlyph
import org.hexagonqwen4.hexa.ui.common.PrimaryButton
import org.hexagonqwen4.hexa.ui.drawer.ConversationDrawer
import org.hexagonqwen4.hexa.ui.engine.EnginePill
import org.hexagonqwen4.hexa.ui.engine.EngineSheetContent
import org.hexagonqwen4.hexa.ui.settings.SettingsSheetContent
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType
import org.hexagonqwen4.hexa.ui.workspace.WorkspaceScreen
import org.hexagonqwen4.hexa.skills.Skill
import org.hexagonqwen4.hexa.ui.markdown.HtmlPreviewDialog
import org.hexagonqwen4.hexa.ui.markdown.LocalHtmlPreview
import org.hexagonqwen4.hexa.ui.skills.SkillStarters
import org.hexagonqwen4.hexa.ui.skills.SkillsSheetContent
import androidx.compose.runtime.CompositionLocalProvider
import androidx.lifecycle.compose.LifecycleResumeEffect
import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import androidx.activity.result.PickVisualMediaRequest
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import org.hexagonqwen4.hexa.ui.markdown.LocalCodeSaver
import androidx.compose.ui.unit.Density
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File

private enum class Sheet { Engine, Settings, Skills, WhatsNew }

@OptIn(ExperimentalMaterial3Api::class, FlowPreview::class)
@Composable
fun ChatScreen(vm: ChatViewModel) {
    val c = Hexa.colors
    val state by vm.state.collectAsStateWithLifecycle()
    val engine by vm.engine.ui.collectAsStateWithLifecycle()
    val sessions by vm.sessions.collectAsStateWithLifecycle()
    val reasoning by vm.prefs.reasoning.collectAsStateWithLifecycle()
    val laptopPolicy by vm.prefs.laptopPolicy.collectAsStateWithLifecycle()
    val allSkills by vm.skills.collectAsStateWithLifecycle()
    val skills = remember(allSkills) { allSkills.filter { it.enabled } }
    var previewHtml by remember { mutableStateOf<Pair<String, String>?>(null) }

    val scope = rememberCoroutineScope()
    val drawer = rememberDrawerState(DrawerValue.Closed)
    val keyboard = LocalSoftwareKeyboardController.current
    val snackbar = remember { SnackbarHostState() }
    val input = rememberTextFieldState()
    val inputFocus = remember { FocusRequester() }
    var sheet by rememberSaveable { mutableStateOf<Sheet?>(null) }
    var workspaceOpen by rememberSaveable { mutableStateOf(false) }
    var renameTarget by remember { mutableStateOf<SessionRow?>(null) }
    var deleteTarget by remember { mutableStateOf<SessionRow?>(null) }
    val listState = rememberLazyListState()
    val follow = remember { mutableStateOf(true) }

    val ctx = LocalContext.current
    val speaking by vm.speaker.speaking.collectAsStateWithLifecycle()
    val searchHits by vm.searchHits.collectAsStateWithLifecycle()
    var detailsFor by remember { mutableStateOf<ChatMessage?>(null) }

    // Attach: gallery photo, a new camera photo, or any file.
    val filePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) vm.attach(uri)
    }
    val photoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.attach(uri)
    }
    var cameraUri by rememberSaveable { mutableStateOf<String?>(null) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        val u = cameraUri
        if (ok && u != null) vm.attach(Uri.parse(u))
    }
    val attach = remember(ctx) {
        AttachActions(
            onPhoto = { photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
            onCamera = {
                val uri = newCameraUri(ctx)
                cameraUri = uri.toString()
                runCatching { camera.launch(uri) }.onFailure { scope.launch { snackbar.showSnackbar("No camera app is available.") } }
            },
            onFile = { filePicker.launch(arrayOf("*/*")) },
            cameraAvailable = ctx.packageManager.hasSystemFeature(PackageManager.FEATURE_CAMERA_ANY),
        )
    }

    // Save a code block from a reply as a file.
    var pendingCode by remember { mutableStateOf<String?>(null) }
    val codeSaver = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
        val code = pendingCode
        if (uri != null && code != null) vm.saveText(uri, code, "File saved.")
        pendingCode = null
    }
    val saveCode: (String, String) -> Unit = remember { { name, code -> pendingCode = code; codeSaver.launch(name) } }

    // Export a chat as a Markdown file.
    var exportId by remember { mutableStateOf<String?>(null) }
    val exporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/markdown")) { uri ->
        val id = exportId
        if (uri != null && id != null) vm.exportChat(id, uri)
        exportId = null
    }
    val shareChat: (SessionRow) -> Unit = { row ->
        scope.launch {
            val md = vm.chatMarkdown(row.id)
            when {
                md == null -> {}
                md.length > 300_000 -> snackbar.showSnackbar("This chat is too long to share as text. Export it to a file instead.")
                else -> shareText(ctx, md, row.title)
            }
        }
    }

    // Voice input: offline dictation into the composer.
    val voice = rememberVoiceInput()
    var voiceBase by remember { mutableStateOf("") }
    // Hands-free: a message that came from the mic gets its reply read aloud (Settings can turn this off).
    var draftFromVoice by remember { mutableStateOf(false) }
    var awaitingSpokenReply by remember { mutableStateOf(false) }
    val startVoice: () -> Unit = {
        val t = input.text.toString()
        voiceBase = if (t.isNotBlank() && !t.endsWith(" ") && !t.endsWith("\n")) "$t " else t
        voice.start(
            onText = { heard, final -> input.setTextAndPlaceCursorAtEnd(voiceBase + heard); if (final) draftFromVoice = true },
            onError = { msg -> scope.launch { snackbar.showSnackbar(msg) } },
        )
    }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startVoice() else scope.launch { snackbar.showSnackbar("Allow microphone access to use voice input.") }
    }
    val onMic: () -> Unit = {
        when {
            voice.listening -> voice.stop()
            ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED -> startVoice()
            else -> micPermission.launch(Manifest.permission.RECORD_AUDIO)
        }
    }
    LaunchedEffect(state.voiceRequest) { if (state.voiceRequest > 0 && voice.available && !voice.listening) onMic() }
    LaunchedEffect(state.generating) { if (state.generating && voice.listening) voice.stop() }

    val actions = remember(vm) {
        MessageActions(
            onRegenerate = vm::regenerate,
            onEdit = vm::editLast,
            onContinue = vm::continueReply,
            onSpeak = { m ->
                if (!vm.speaker.toggle(m.id, m.text)) {
                    scope.launch { snackbar.showSnackbar("Read aloud needs a text-to-speech voice. Add one in your phone's settings.") }
                }
            },
            onShare = { text -> shareText(ctx, text, null) },
            onDetails = { m -> detailsFor = m },
            onRetryThinking = vm::retryThinking,
        )
    }

    LaunchedEffect(Unit) {
        vm.events.collect { ev ->
            when (ev) {
                is UiEvent.Toast -> snackbar.showSnackbar(ev.message)
                is UiEvent.FillComposer -> {
                    input.setTextAndPlaceCursorAtEnd(ev.text)
                    runCatching { inputFocus.requestFocus() }
                    keyboard?.show()
                }
            }
        }
    }
    LaunchedEffect(drawer.targetValue) { if (drawer.targetValue == DrawerValue.Open) keyboard?.hide() }
    // Switching chats lands at the newest message.
    LaunchedEffect(state.sessionId) {
        if (state.focusQuery != null) return@LaunchedEffect // a search result decides where to land
        follow.value = true
        if (state.messages.isNotEmpty()) listState.scrollToItem(state.messages.lastIndex)
    }
    // Opened from a search result: land on the message that matched and flash it briefly.
    var highlightId by remember { mutableStateOf<Long?>(null) }
    LaunchedEffect(state.focusQuery, state.messages) {
        val q = state.focusQuery ?: return@LaunchedEffect
        if (state.messages.isEmpty()) return@LaunchedEffect
        val msgs = state.messages
        val idx = msgs.indexOfFirst { it.text.contains(q, ignoreCase = true) }
        if (idx < 0) {
            follow.value = true
            listState.scrollToItem(msgs.lastIndex)
        } else {
            follow.value = false
            listState.scrollToItem(idx)
            highlightId = msgs[idx].id
        }
        vm.consumeFocus() // last: clearing the query restarts this effect
    }
    LaunchedEffect(highlightId) {
        if (highlightId != null) { kotlinx.coroutines.delay(2200); highlightId = null }
    }
    BackHandler(drawer.isOpen) { scope.launch { drawer.close() } }
    LifecycleResumeEffect(Unit) { vm.refreshSkills(); onPauseOrDispose { } }
    // After an update, say once what changed. A brand-new install (no chats yet) skips it.
    LaunchedEffect(Unit) {
        if (vm.prefs.seenWhatsNew < WHATS_NEW_VERSION) {
            if (sessions.isNotEmpty() && sheet == null) sheet = Sheet.WhatsNew
            vm.prefs.seenWhatsNew = WHATS_NEW_VERSION
        }
    }

    // A soft tick when a reply finishes, and one heads-up if the phone starts throttling mid-reply.
    val view = LocalView.current
    var wasGenerating by remember { mutableStateOf(false) }
    LaunchedEffect(state.generating) {
        if (wasGenerating && !state.generating) {
            view.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            if (awaitingSpokenReply && vm.prefs.speakAfterVoice.value) {
                state.messages.lastOrNull()?.takeIf { !it.isUser && it.text.isNotEmpty() && it.error == null }
                    ?.let { vm.speaker.toggle(it.id, it.text) }
            }
            awaitingSpokenReply = false
        }
        wasGenerating = state.generating
    }
    // A tool asking for your OK gets a nudge you can feel, since the reply is paused until you answer.
    LaunchedEffect(Unit) {
        vm.live.map { it?.approval != null }.distinctUntilChanged().collect { if (it) view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS) }
    }
    val hotNow = engine.device.hot && state.generating
    LaunchedEffect(hotNow) {
        if (hotNow) snackbar.showSnackbar("The phone is hot, so replies are slowing down.")
    }

    // Per-chat drafts: park the composer text when you leave a chat, bring it back when you return.
    var draftSid by remember { mutableStateOf<String?>(null) }
    var draftSeen by remember { mutableStateOf(0) }
    LaunchedEffect(state.sessionId, state.draftReload) {
        val prev = draftSid
        if (state.sessionId.isEmpty()) return@LaunchedEffect
        if (prev == state.sessionId && draftSeen == state.draftReload) return@LaunchedEffect
        if (prev != null && prev != state.sessionId) vm.saveDraft(prev, input.text.toString())
        input.setTextAndPlaceCursorAtEnd(vm.draftFor(state.sessionId))
        draftSid = state.sessionId
        draftSeen = state.draftReload
    }
    LaunchedEffect(Unit) {
        snapshotFlow { input.text.toString() }.debounce(400).collect { t -> draftSid?.let { vm.saveDraft(it, t) } }
    }

    val send: () -> Unit = {
        if (voice.listening) voice.stop()
        if (vm.send(input.text.toString())) {
            awaitingSpokenReply = draftFromVoice
            draftFromVoice = false
            vm.speaker.stop()
            view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
            input.clearText()
            follow.value = true
        }
    }

    CompositionLocalProvider(
        LocalHtmlPreview provides { code, lang -> previewHtml = code to lang },
        LocalCodeSaver provides saveCode,
    ) {
        Box(Modifier.fillMaxSize()) {
            ModalNavigationDrawer(
                drawerState = drawer,
                drawerContent = {
                    ModalDrawerSheet(
                        drawerContainerColor = c.bg,
                        drawerShape = RoundedCornerShape(topEnd = 24.dp, bottomEnd = 24.dp),
                        windowInsets = WindowInsets(0),
                    ) {
                        ConversationDrawer(
                            sessions = sessions,
                            currentId = state.sessionId,
                            onSelect = { id -> vm.selectSession(id); scope.launch { drawer.close() } },
                            onNewChat = { vm.newChat(); scope.launch { drawer.close() } },
                            onRename = { renameTarget = it },
                            onArchive = { row, a -> vm.setArchived(row.id, a) },
                            onDelete = { deleteTarget = it },
                            onPin = { row, on -> vm.setPinned(row.id, on) },
                            onShare = shareChat,
                            onExport = { row -> exportId = row.id; exporter.launch(fileNameFor(row.title)) },
                            searchHits = searchHits,
                            onQuery = vm::searchChats,
                            onOpenHit = { hit, q -> vm.selectSession(hit.sessionId, q); scope.launch { drawer.close() } },
                            replyingId = state.generatingSessionId?.takeIf { state.generating },
                            onOpenSettings = { scope.launch { drawer.close() }; sheet = Sheet.Settings },
                            onOpenWorkspace = { scope.launch { drawer.close() }; workspaceOpen = true },
                        )
                    }
                },
            ) {
                Column(Modifier.fillMaxSize().background(c.bg)) {
                    TopBar(
                        engine = engine,
                        onMenu = { scope.launch { drawer.open() } },
                        onPill = { keyboard?.hide(); sheet = Sheet.Engine },
                        onNewChat = { vm.newChat() },
                        newChatEnabled = state.messages.isNotEmpty(),
                    )
                    Box(Modifier.weight(1f).fillMaxWidth()) {
                        ChatBody(vm, state, engine, listState, follow, skills, actions, speaking, highlightId) { sk ->
                            vm.pickSkill(sk)
                            runCatching { inputFocus.requestFocus() }
                            keyboard?.show()
                        }
                        Box(
                            Modifier.align(Alignment.BottomCenter).fillMaxWidth().height(18.dp)
                                .background(androidx.compose.ui.graphics.Brush.verticalGradient(listOf(c.bg.copy(alpha = 0f), c.bg)))
                        )
                        JumpToLatest(listState, follow, Modifier.align(Alignment.BottomCenter).padding(bottom = 12.dp))
                        SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).padding(horizontal = 16.dp, vertical = 8.dp)) { data ->
                            Snackbar(data, containerColor = c.raised, contentColor = c.ink, shape = RoundedCornerShape(14.dp))
                        }
                    }
                    Composer(
                        input = input,
                        generating = state.generating,
                        attachment = state.attachment,
                        attachmentLoading = state.attachmentLoading,
                        reasoning = reasoning,
                        onReasoning = vm.prefs::setReasoning,
                        laptopBusy = engine.phase == EnginePhase.Serving,
                        laptopPolicy = laptopPolicy,
                        onLaptopPolicy = vm.prefs::setLaptopPolicy,
                        placeholder = when {
                            voice.listening -> "Listening…"
                            state.contextResetPending -> "Message Qwen4 (fresh context)"
                            state.activeSkill != null -> skillPlaceholder(state.activeSkill!!)
                            else -> "Message Qwen4"
                        },
                        activeSkill = state.activeSkill,
                        skills = skills,
                        onPickSkill = vm::pickSkill,
                        onOpenSkills = { keyboard?.hide(); sheet = Sheet.Skills },
                        attach = attach,
                        voice = VoiceUi(voice.available, voice.listening, voice.level, onMic),
                        onClearAttachment = vm::clearAttachment,
                        onSend = send,
                        onStop = vm::stop,
                        focusRequester = inputFocus,
                        busyElsewhere = state.generatingSessionId?.takeIf { state.generating && it != state.sessionId }
                            ?.let { gid -> sessions.firstOrNull { it.id == gid }?.title ?: "another chat" },
                        onOpenBusy = { state.generatingSessionId?.let { vm.selectSession(it) } },
                        onPasteImage = vm::attach,
                        modifier = Modifier
                            .align(Alignment.CenterHorizontally)
                            .widthIn(max = 800.dp)
                            .windowInsetsPadding(WindowInsets.navigationBars.union(WindowInsets.ime)),
                    )
                }
            }

            if (sheet != null) {
                val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
                ModalBottomSheet(
                    onDismissRequest = { sheet = null },
                    sheetState = sheetState,
                    containerColor = c.surface,
                    contentColor = c.ink,
                    scrimColor = c.scrim,
                    dragHandle = { BottomSheetDefaults.DragHandle(color = c.line) },
                    contentWindowInsets = { WindowInsets(0) },
                ) {
                    when (sheet) {
                        Sheet.Engine -> {
                            val idle by vm.prefs.idleKill.collectAsStateWithLifecycle()
                            EngineSheetContent(
                                ui = engine,
                                idleKill = idle,
                                onIdleKill = vm.prefs::setIdleKill,
                                laptopPolicy = laptopPolicy,
                                onLaptopPolicy = vm.prefs::setLaptopPolicy,
                                canResetContext = state.messages.isNotEmpty() && !state.generating,
                                onStart = vm::startModel,
                                onKill = vm::killModel,
                                onResetContext = vm::resetContext,
                                onOpenSettings = { sheet = Sheet.Settings },
                                chatSpeeds = state.messages.filter { !it.isUser && it.tokS > 0.05 && !it.stopped }
                                    .takeLast(12).map { it.tokS to it.prefillTokS },
                            )
                        }
                        Sheet.Settings -> {
                            val sampling by vm.prefs.sampling.collectAsStateWithLifecycle()
                            val web by vm.prefs.web.collectAsStateWithLifecycle()
                            val files by vm.prefs.files.collectAsStateWithLifecycle()
                            val shell by vm.prefs.shell.collectAsStateWithLifecycle()
                            val theme by vm.prefs.theme.collectAsStateWithLifecycle()
                            val loopPref by vm.prefs.loopMode.collectAsStateWithLifecycle()
                            val textSize by vm.prefs.textSize.collectAsStateWithLifecycle()
                            val speakAfterVoice by vm.prefs.speakAfterVoice.collectAsStateWithLifecycle()
                            val active = remember(sheet, skills) {
                            val custom = vm.workspace.isSystemEnabled() && vm.workspace.readSystemPrompt().isNotBlank()
                            (if (custom) 1 else 0) + skills.size
                        }
                            SettingsSheetContent(
                                ui = engine, generating = state.generating,
                                sampling = sampling, onSampling = vm.prefs::setSampling,
                                web = web, onWeb = vm.prefs::setWeb,
                                files = files, onFiles = vm.prefs::setFiles,
                                shell = shell, onShell = vm.prefs::setShell,
                                theme = theme, onTheme = vm.prefs::setTheme,
                                loopPref = loopPref,
                                activeInstructions = active,
                                onPrecision = vm::setPrecision,
                                onMtp = vm::setMtp,
                                onLoop = vm::setLoop,
                                onOpenWorkspace = { sheet = null; workspaceOpen = true },
                                textSize = textSize, onTextSize = vm.prefs::setTextSize,
                                speakAfterVoice = speakAfterVoice, onSpeakAfterVoice = vm.prefs::setSpeakAfterVoice,
                                onWhatsNew = { sheet = Sheet.WhatsNew },
                            )
                        }
                        Sheet.Skills -> SkillsSheetContent(
                            skills = skills,
                            active = state.activeSkill,
                            onPick = { sk -> vm.pickSkill(sk); sheet = null },
                            onManage = { sheet = null; workspaceOpen = true },
                        )
                        Sheet.WhatsNew -> WhatsNewContent(onDone = { sheet = null })
                        null -> {}
                    }
                }
            }

            if (workspaceOpen) {
                WorkspaceScreen(vm.workspace, vm.skillRegistry, onBack = { workspaceOpen = false; vm.refreshSkills() })
            }
            previewHtml?.let { (code, lang) -> HtmlPreviewDialog(code, lang) { previewHtml = null } }
        }
    }

    detailsFor?.let { m -> ReplyDetailsDialog(m) { detailsFor = null } }
    renameTarget?.let { row ->
        RenameDialog(row, onDismiss = { renameTarget = null }, onConfirm = { t -> vm.renameSession(row.id, t); renameTarget = null })
    }
    deleteTarget?.let { row ->
        AlertDialog(
            onDismissRequest = { deleteTarget = null },
            title = { Text("Delete this chat?") },
            text = { Text("“${row.title}” and its saved context are removed from this phone.") },
            confirmButton = { TextButton(onClick = { vm.deleteSession(row.id); deleteTarget = null }) { Text("Delete", color = c.danger) } },
            dismissButton = { TextButton(onClick = { deleteTarget = null }) { Text("Cancel") } },
            containerColor = c.surface,
        )
    }
}

/** Collects the live reply here so its 20 Hz updates recompose only the message list, not the composer. */
@Composable
private fun ChatBody(
    vm: ChatViewModel,
    state: org.hexagonqwen4.hexa.chat.ChatState,
    engine: EngineUi,
    listState: LazyListState,
    follow: androidx.compose.runtime.MutableState<Boolean>,
    skills: List<Skill>,
    actions: MessageActions,
    speaking: Long?,
    highlightId: Long?,
    onPickSkill: (Skill) -> Unit,
) {
    val live by vm.live.collectAsStateWithLifecycle()
    val showLive = live?.takeIf { l -> l.sessionId == state.sessionId && state.messages.none { it.id == l.id } }
    if (state.messages.isEmpty() && showLive == null) {
        EmptyState(engine, onStart = vm::startModel, skills = if (state.activeSkill == null) skills else emptyList(), onPickSkill = onPickSkill)
    } else {
        // The chat text size setting scales message text only; the app's controls keep their size.
        val textSize by vm.prefs.textSize.collectAsStateWithLifecycle()
        val d = LocalDensity.current
        CompositionLocalProvider(LocalDensity provides Density(d.density, d.fontScale * textSize.scale)) {
        MessageList(
            listState = listState,
            follow = follow,
            messages = state.messages,
            live = showLive,
            generating = state.generating,
            onApprove = vm::answerApproval,
            actions = actions,
            speaking = speaking,
            highlightId = highlightId,
        )
        }
    }
}

@Composable
internal fun TopBar(engine: EngineUi, onMenu: () -> Unit, onPill: () -> Unit, onNewChat: () -> Unit, newChatEnabled: Boolean) {
    Box(
        Modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .heightIn(min = 60.dp)
            .padding(horizontal = 4.dp)
    ) {
        HexaIconButton(Icons.Outlined.Menu, "Open chats", onMenu, Modifier.align(Alignment.CenterStart))
        EnginePill(engine, onPill, Modifier.align(Alignment.Center).widthIn(max = 240.dp))
        HexaIconButton(Icons.Outlined.EditNote, "New chat", onNewChat, Modifier.align(Alignment.CenterEnd), enabled = newChatEnabled)
    }
}

@Composable
internal fun MessageList(
    listState: LazyListState,
    follow: androidx.compose.runtime.MutableState<Boolean>,
    messages: List<ChatMessage>,
    live: LiveTurn?,
    generating: Boolean,
    onApprove: (Boolean) -> Unit,
    actions: MessageActions,
    speaking: Long?,
    highlightId: Long? = null,
) {
    // Any drag or fling toward older messages releases the bottom lock immediately.
    val release = remember {
        object : NestedScrollConnection {
            override fun onPreScroll(available: Offset, source: NestedScrollSource): Offset {
                if (source == NestedScrollSource.UserInput && available.y > 0.5f) follow.value = false
                return Offset.Zero
            }
        }
    }
    // Scrolling back down to the end re-engages it.
    LaunchedEffect(listState) {
        snapshotFlow { listState.isScrollInProgress to listState.canScrollForward }.collect { (scrolling, canFwd) ->
            if (!follow.value && !canFwd && listState.lastScrolledForward) follow.value = true
            @Suppress("UNUSED_EXPRESSION") scrolling
        }
    }
    // While locked, follow growth of the newest item after every layout pass.
    LaunchedEffect(listState) {
        snapshotFlow {
            val li = listState.layoutInfo
            val last = li.visibleItemsInfo.lastOrNull()
            Triple(li.totalItemsCount, (last?.index ?: 0) * 100_000L + (last?.size ?: 0), li.viewportEndOffset)
        }.collect {
            if (follow.value && listState.canScrollForward) {
                try {
                    listState.scrollBy(100_000f)
                } catch (e: CancellationException) {
                    if (!isActive) throw e // a user drag pre-empted us; the lock was released by it
                }
            }
        }
    }

    val lastUser = messages.indexOfLast { it.isUser }
    // On wide screens (unfolded, tablet, landscape) keep lines a readable length, centred.
    BoxWithConstraints(Modifier.fillMaxSize()) {
    val side = maxOf(18.dp, (maxWidth - 760.dp) / 2)
    LazyColumn(
        state = listState,
        modifier = Modifier.fillMaxSize().nestedScroll(release),
        contentPadding = PaddingValues(start = side, end = side, top = 8.dp, bottom = 28.dp),
        verticalArrangement = Arrangement.spacedBy(22.dp),
    ) {
        itemsIndexed(messages, key = { _, m -> m.id }, contentType = { _, m -> if (m.isUser) 0 else 1 }) { idx, m ->
            val glow by animateColorAsState(
                if (m.id == highlightId) Hexa.colors.raised else androidx.compose.ui.graphics.Color.Transparent,
                tween(if (m.id == highlightId) 150 else 900), label = "searchGlow",
            )
            Box(Modifier.background(glow, RoundedCornerShape(16.dp))) {
            if (m.isUser) {
                Column {
                    UserBubble(m, canEdit = !generating && idx == lastUser && m.imagePath == null, onEdit = actions.onEdit)
                    if (idx == messages.lastIndex && !generating && live == null) UnansweredRow(actions.onRegenerate)
                }
            } else {
                val prevUser = messages.getOrNull(idx - 1)
                AssistantBlock(
                    m,
                    isLast = idx == messages.lastIndex && live == null,
                    canRegenerate = !generating && prevUser?.isUser == true && prevUser.imagePath == null,
                    actions = actions,
                    speaking = speaking == m.id,
                )
            }
            }
        }
        if (live != null) {
            item(key = live.id, contentType = 2) { LiveBlock(live, onApprove) }
        }
    }
    }
}

@Composable
private fun UnansweredRow(onRetry: () -> Unit) {
    val c = Hexa.colors
    Row(Modifier.fillMaxWidth().padding(top = 10.dp), horizontalArrangement = Arrangement.End, verticalAlignment = Alignment.CenterVertically) {
        Text("No reply yet", style = HexaType.caption, color = c.inkFaint)
        Text(
            "Ask again", style = HexaType.label, color = c.ink,
            modifier = Modifier.padding(start = 6.dp).clip(RoundedCornerShape(10.dp)).clickable(onClick = onRetry).padding(horizontal = 10.dp, vertical = 12.dp),
        )
    }
}

@Composable
private fun JumpToLatest(listState: LazyListState, follow: androidx.compose.runtime.MutableState<Boolean>, modifier: Modifier) {
    val c = Hexa.colors
    val scope = rememberCoroutineScope()
    val visible = !follow.value && listState.canScrollForward
    AnimatedVisibility(visible, modifier, enter = fadeIn() + scaleIn(initialScale = 0.8f), exit = fadeOut() + scaleOut(targetScale = 0.8f)) {
        Box(
            Modifier
                .size(44.dp)
                .shadow(6.dp, CircleShape)
                .clip(CircleShape)
                .background(c.raised)
                .border(1.dp, c.line, CircleShape)
                .clickable(onClickLabel = "Jump to latest message") {
                    follow.value = true
                    scope.launch {
                        val n = listState.layoutInfo.totalItemsCount
                        if (n > 0) listState.animateScrollToItem(n - 1)
                        listState.scrollBy(100_000f)
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            Icon(Icons.Outlined.KeyboardArrowDown, "Jump to latest", tint = c.ink, modifier = Modifier.size(26.dp))
        }
    }
}

@Composable
internal fun EmptyState(
    engine: EngineUi,
    onStart: () -> Unit,
    skills: List<Skill> = emptyList(),
    onPickSkill: (Skill) -> Unit = {},
) {
    val c = Hexa.colors
    val (title, body) = when (engine.phase) {
        EnginePhase.Warm, EnginePhase.Generating -> "Ask anything" to "Qwen4 is loaded and answers on this phone."
        EnginePhase.Waking -> "Loading Qwen4" to "This takes a few seconds."
        EnginePhase.Serving -> "Your laptop is using the model" to "You can still send a message. It waits its turn unless you choose to interrupt."
        EnginePhase.Off -> "The model is off" to "Send a message to wake it, or start it now so the first reply comes faster."
        EnginePhase.Stopped -> "The engine isn't running" to (engine.error ?: "Start the model to chat on this phone.")
    }
    Column(
        Modifier.fillMaxSize().padding(horizontal = 40.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        HexagonGlyph(engine.phase, c.forPhase(engine.phase), 64.dp)
        Spacer(Modifier.height(20.dp))
        Text(title, style = HexaType.h1, color = c.ink, textAlign = TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        Text(body, style = HexaType.body, color = c.inkMuted, textAlign = TextAlign.Center)
        if (engine.phase == EnginePhase.Off || engine.phase == EnginePhase.Stopped) {
            Spacer(Modifier.height(24.dp))
            PrimaryButton("Start model", onStart, icon = Icons.Outlined.PlayArrow)
        }
        if (skills.isNotEmpty()) {
            Spacer(Modifier.height(36.dp))
            Text("Or start with a skill", style = HexaType.label, color = c.inkFaint)
            Spacer(Modifier.height(12.dp))
            SkillStarters(skills, onPickSkill, Modifier.fillMaxWidth())
        }
        Spacer(Modifier.height(48.dp))
    }
}

private fun skillPlaceholder(s: Skill): String = when (s.id) {
    "deep-research" -> "What should I research?"
    "socratic-tutor" -> "What do you want to learn?"
    "design" -> "Describe the screen, flow or copy"
    "writing-editor" -> "Paste your draft"
    "travel-kit" -> "Where are you going?"
    else -> "Message, using ${s.title}"
}

@Composable
private fun RenameDialog(row: SessionRow, onDismiss: () -> Unit, onConfirm: (String) -> Unit) {
    val c = Hexa.colors
    val field: TextFieldState = rememberTextFieldState(row.title)
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Rename chat") },
        text = {
            androidx.compose.foundation.text.BasicTextField(
                state = field,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(c.raised)
                    .padding(14.dp),
                textStyle = HexaType.body.copy(color = c.ink),
                cursorBrush = androidx.compose.ui.graphics.SolidColor(c.ink),
                lineLimits = androidx.compose.foundation.text.input.TextFieldLineLimits.SingleLine,
            )
        },
        confirmButton = { TextButton(onClick = { onConfirm(field.text.toString()) }) { Text("Rename") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
        containerColor = c.surface,
    )
}

/** A content:// address the camera app can write a new photo to. */
private fun newCameraUri(ctx: Context): Uri {
    val dir = File(ctx.cacheDir, "camera").apply { mkdirs() }
    // Old captures are already copied into the chat as thumbnails; don't let them pile up.
    dir.listFiles()?.filter { System.currentTimeMillis() - it.lastModified() > 86_400_000L }?.forEach { it.delete() }
    val f = File(dir, "photo_${System.currentTimeMillis()}.jpg")
    return FileProvider.getUriForFile(ctx, "org.hexagonqwen4.hexa.files", f)
}

internal fun shareText(ctx: Context, text: String, subject: String?) {
    val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text)
    if (subject != null) send.putExtra(Intent.EXTRA_SUBJECT, subject)
    runCatching { ctx.startActivity(Intent.createChooser(send, null).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
}

/** A tidy file name for an exported chat. */
internal fun fileNameFor(title: String): String {
    val base = title.replace(Regex("[^\\p{L}\\p{N} ._-]"), "").trim().take(60).ifEmpty { "Chat" }
    return "$base.md"
}
