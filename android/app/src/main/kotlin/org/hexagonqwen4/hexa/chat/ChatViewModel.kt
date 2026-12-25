package org.hexagonqwen4.hexa.chat

import android.app.Application
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.SystemClock
import androidx.compose.runtime.Immutable
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.hexagonqwen4.hexa.AgentTools
import org.hexagonqwen4.hexa.DocumentParser
import org.hexagonqwen4.hexa.EngineService
import org.hexagonqwen4.hexa.FileTools
import org.hexagonqwen4.hexa.HexaApp
import org.hexagonqwen4.hexa.ImageHelper
import org.hexagonqwen4.hexa.SessionStore
import org.hexagonqwen4.hexa.ShizukuBridge
import org.hexagonqwen4.hexa.data.ChatRequest
import org.hexagonqwen4.hexa.data.LaptopPolicy
import org.hexagonqwen4.hexa.engine.EnginePhase
import org.hexagonqwen4.hexa.engine.ReplyNotifications
import org.hexagonqwen4.hexa.skills.Harness
import org.hexagonqwen4.hexa.skills.Skill
import org.hexagonqwen4.hexa.skills.SkillLoad
import org.hexagonqwen4.hexa.skills.SkillParser
import java.util.concurrent.atomic.AtomicLong

@Immutable
data class ChatState(
    val sessionId: String = "",
    val title: String = "New chat",
    val messages: List<ChatMessage> = emptyList(),
    val generating: Boolean = false,
    /** Session the in-flight reply belongs to (may differ from [sessionId] after switching chats). */
    val generatingSessionId: String? = null,
    val attachment: Attachment? = null,
    val attachmentLoading: Boolean = false,
    val contextResetPending: Boolean = false,
    /** Skill picked with the chip or a /command; applies to every message until cleared. */
    val activeSkill: Skill? = null,
    /** Bumped when the composer should reload this chat's draft (text shared in from another app). */
    val draftReload: Int = 0,
    /** Bumped when voice input should start by itself (the "Speak" launcher shortcut). */
    val voiceRequest: Int = 0,
    /** Text to scroll to and highlight once this chat is open (from a search result). */
    val focusQuery: String? = null,
)

sealed interface UiEvent {
    data class Toast(val message: String) : UiEvent
    data class FillComposer(val text: String) : UiEvent
}

class ChatViewModel(application: Application) : AndroidViewModel(application) {

    private val hexa = application as HexaApp
    val engine = hexa.engine
    val prefs = hexa.prefs
    val workspace = hexa.workspace
    val skillRegistry = hexa.skills
    val skills: StateFlow<List<Skill>> = hexa.skills.skills
    private val store: SessionStore = hexa.sessions
    private val http = engine.http
    private val ids = AtomicLong(1)
    /** All chat-file writes go through one serial queue: off the UI thread, still in order. */
    private val storeIo = Dispatchers.IO.limitedParallelism(1)

    private fun persist(sid: String, msgs: List<ChatMessage>) {
        val snapshot = msgs.map { it.toStore() }
        viewModelScope.launch(storeIo) { if (store.findById(sid) != null) store.saveMessages(sid, snapshot) }
    }

    private val _state = MutableStateFlow(ChatState())
    val state: StateFlow<ChatState> = _state.asStateFlow()

    private val _live = MutableStateFlow<LiveTurn?>(null)
    val live: StateFlow<LiveTurn?> = _live.asStateFlow()

    private val _sessions = MutableStateFlow<List<SessionRow>>(emptyList())
    val sessions: StateFlow<List<SessionRow>> = _sessions.asStateFlow()

    private val _events = MutableSharedFlow<UiEvent>(extraBufferCapacity = 16)
    val events: SharedFlow<UiEvent> = _events.asSharedFlow()

    @Volatile private var stopRequested = false
    @Volatile private var approval: CompletableDeferred<Boolean>? = null
    private var turnJob: Job? = null
    private var titleJob: Job? = null
    private val freshContextFor = HashSet<String>()

    /** Read aloud, using the phone's offline text-to-speech voice. */
    val speaker = Speaker(application)

    private val _searchHits = MutableStateFlow<List<ChatText.Hit>>(emptyList())
    /** Message-text matches for the drawer search (titles are matched in the UI). */
    val searchHits: StateFlow<List<ChatText.Hit>> = _searchHits.asStateFlow()
    private var searchJob: Job? = null
    /** sessionId -> (updatedAt, texts) so repeated searches don't re-read every chat file. */
    private val searchCache = HashMap<String, Pair<Long, List<String>>>()

    init {
        val saved = prefs.lastSession
        val target = store.findById(saved) ?: store.listActive().firstOrNull()
        if (target != null) openSession(target.id, preload = false) else openDraft()
        refreshSessions()
        engine.startService()
    }

    // ------------------------------------------------------------------ sessions

    fun refreshSessions() {
        val pins = prefs.pinned.value
        val active = store.listActive().map { it.toRow(false, it.id in pins) }
        val archived = store.listArchived().map { it.toRow(true, false) }
        _sessions.value = active.sortedByDescending { it.pinned } + archived
    }

    private fun SessionStore.Session.toRow(arch: Boolean, pinned: Boolean) =
        SessionRow(id, title ?: "Chat", updatedAt, arch, store.hasCheckpoint(id), pinned)

    fun setPinned(id: String, pinned: Boolean) {
        prefs.setPinned(id, pinned)
        refreshSessions()
    }

    /** Searches every chat's messages; results land in [searchHits]. Titles are matched by the drawer itself. */
    fun searchChats(query: String) {
        searchJob?.cancel()
        val q = query.trim()
        if (q.length < 2) { _searchHits.value = emptyList(); return }
        searchJob = viewModelScope.launch(storeIo) {
            delay(150) // typing debounce
            val rows = store.listActive() + store.listArchived()
            val hits = ArrayList<ChatText.Hit>()
            for (r in rows) {
                val cached = searchCache[r.id]
                val texts = if (cached != null && cached.first == r.updatedAt) cached.second else {
                    store.loadMessages(r.id).mapNotNull { m -> m.text?.takeIf { it.isNotEmpty() } }
                        .also { searchCache[r.id] = r.updatedAt to it }
                }
                ChatText.findIn(r.id, r.title ?: "Chat", texts, q)?.let { hits += it }
                if (hits.size >= 30) break
            }
            _searchHits.value = hits
        }
    }

    /** A Markdown copy of a chat, for Share and Export. */
    suspend fun chatMarkdown(id: String): String? = withContext(storeIo) {
        val s = store.findById(id) ?: return@withContext null
        val msgs = store.loadMessages(id).map { ChatMessage.fromStore(0, it) }
        ChatText.toMarkdown(s.title ?: "Chat", msgs)
    }

    /** Writes a chat as Markdown to a file the user picked. */
    fun exportChat(id: String, uri: Uri) {
        viewModelScope.launch {
            val md = chatMarkdown(id) ?: return@launch
            saveText(uri, md, "Chat exported.")
        }
    }

    /** Writes [text] to a file the user picked in the system file dialog. */
    fun saveText(uri: Uri, text: String, done: String) {
        viewModelScope.launch {
            val ok = withContext(Dispatchers.IO) {
                runCatching {
                    getApplication<Application>().contentResolver.openOutputStream(uri, "wt")!!.use { it.write(text.toByteArray()) }
                }.isSuccess
            }
            toast(if (ok) done else "Couldn't write the file.")
        }
    }

    /** Opens a new chat (from a launcher shortcut), optionally with a skill picked or voice input started. */
    fun startFromShortcut(skillId: String?, voice: Boolean) {
        if (_state.value.generating) { toast("Hexa is still replying in another chat."); }
        openDraftIfNeeded()
        skillId?.let { id -> skillRegistry.find(id)?.takeIf { it.enabled }?.let { pickSkill(it) } }
        if (voice) _state.update { it.copy(voiceRequest = it.voiceRequest + 1) }
    }

    /** Something shared from another app: start a new chat with it in the composer, ready to ask about. */
    fun receiveShare(text: String?, subject: String?, uri: Uri?) {
        openDraftIfNeeded()
        val sid = _state.value.sessionId
        val body = listOfNotNull(subject?.trim()?.takeIf { it.isNotEmpty() && text?.contains(it) != true }, text?.trim())
            .filter { it.isNotEmpty() }.joinToString("\n\n")
        if (body.isNotEmpty()) {
            prefs.setDraft(sid, body)
            _state.update { it.copy(draftReload = it.draftReload + 1) }
        }
        if (uri != null) attach(uri)
    }

    private fun openDraftIfNeeded() {
        val st = _state.value
        if (st.messages.isNotEmpty() || store.findById(st.sessionId) != null) openDraft()
    }

    fun newChat() {
        if (_state.value.messages.isEmpty() && store.findById(_state.value.sessionId) == null) return
        openDraft()
    }

    private fun openDraft() {
        val id = store.newDraftId()
        prefs.lastSession = ""
        _state.update {
            it.copy(sessionId = id, title = "New chat", messages = emptyList(), attachment = null,
                contextResetPending = false, activeSkill = null)
        }
    }

    fun selectSession(id: String, focus: String? = null) {
        if (id == _state.value.sessionId) {
            if (focus != null) _state.update { it.copy(focusQuery = focus) }
            return
        }
        if (store.findById(id) == null) return
        speaker.stop()
        pendingFocus = focus
        openSession(id, preload = true)
    }

    private var pendingFocus: String? = null
    fun consumeFocus() = _state.update { it.copy(focusQuery = null) }

    private fun openSession(id: String, preload: Boolean) {
        val s = store.findById(id) ?: return openDraft()
        prefs.lastSession = id
        viewModelScope.launch {
            val msgs = withContext(storeIo) { store.loadMessages(id) }.map { ChatMessage.fromStore(ids.getAndIncrement(), it) }
            if (prefs.lastSession != id) return@launch // another chat was opened meanwhile
            applyOpened(id, s.title ?: "Chat", msgs, preload)
        }
    }

    private fun applyOpened(id: String, title: String, msgs: List<ChatMessage>, preload: Boolean) {
        _state.update {
            it.copy(sessionId = id, title = title, messages = msgs, attachment = null,
                contextResetPending = id in freshContextFor, focusQuery = pendingFocus.also { pendingFocus = null },
                activeSkill = msgs.lastOrNull { m -> m.isUser }?.skillId?.let { sk -> skillRegistry.find(sk)?.takeIf { s -> s.enabled } })
        }
        // Warm engine: pull this chat's checkpoint into RAM now so the first reply starts instantly.
        if (preload && msgs.isNotEmpty() && engine.ui.value.phase == EnginePhase.Warm && !_state.value.generating) {
            viewModelScope.launch(Dispatchers.IO) { engine.localOp { http.loadState(id, 30_000) } }
        }
    }

    fun renameSession(id: String, title: String) {
        val t = title.trim()
        if (t.isEmpty()) return
        store.updateTitle(id, t, true)
        if (id == _state.value.sessionId) _state.update { it.copy(title = t) }
        refreshSessions()
    }

    fun setArchived(id: String, archived: Boolean) {
        store.setArchived(id, archived)
        if (archived && id == _state.value.sessionId) {
            store.listActive().firstOrNull()?.let { openSession(it.id, true) } ?: openDraft()
        }
        refreshSessions()
    }

    fun deleteSession(id: String) {
        if (_state.value.generatingSessionId == id) stop()
        val wasCurrent = id == _state.value.sessionId
        store.deleteSession(id)
        freshContextFor.remove(id)
        viewModelScope.launch(Dispatchers.IO) { engine.localOp { http.deleteState(id) } }
        if (wasCurrent) store.listActive().firstOrNull()?.let { openSession(it.id, true) } ?: openDraft()
        refreshSessions()
    }

    // ------------------------------------------------------------------ attachments

    fun attach(uri: Uri) {
        val ctx = getApplication<Application>()
        _state.update { it.copy(attachmentLoading = true) }
        viewModelScope.launch(Dispatchers.IO) {
            val att: Attachment? = if (ImageHelper.isImageUri(ctx, uri)) {
                val img = ImageHelper.load(ctx, uri)
                if (img.error != null) { toast(img.error); null } else Attachment.Image(img)
            } else {
                val doc = DocumentParser.parse(ctx, uri)
                if (doc.error != null) { toast(doc.error); null } else Attachment.Doc(doc.name, doc.text, doc.rawBytes)
            }
            _state.update { it.copy(attachment = att ?: it.attachment, attachmentLoading = false) }
        }
    }

    fun clearAttachment() = _state.update { it.copy(attachment = null) }

    // ------------------------------------------------------------------ sending

    /** Returns true when the message was accepted (the composer should clear). */
    fun send(rawText: String): Boolean {
        val st = _state.value
        if (st.generating || st.sessionId.isEmpty()) return false
        var text = rawText.trim()
        var skill = st.activeSkill?.let { skillRegistry.find(it.id)?.takeIf { s -> s.enabled } }

        // "/research how do..." picks a skill for this and later messages; "/research" alone just picks it.
        var picked = false
        Harness.parseCommand(text)?.let { (cmd, rest) ->
            val s = skillRegistry.byCommand(cmd)
            if (s != null) {
                pickSkill(s)
                skill = s
                text = rest
                picked = true
            }
        }
        val att = st.attachment
        if (text.isEmpty() && att == null) return picked // clear the composer after a bare /command

        val img = (att as? Attachment.Image)?.img
        val doc = att as? Attachment.Doc
        val sid = st.sessionId
        val firstTurn = st.messages.isEmpty()
        val fresh = firstTurn || freshContextFor.remove(sid)
        val inContext = if (fresh) emptySet() else Harness.skillsInContext(st.messages)
        val inject = skill != null && skill.id !in inContext
        val user = ChatMessage(
            id = ids.getAndIncrement(), isUser = true, text = text,
            imagePath = img?.thumbPath, docName = doc?.name, docText = doc?.text,
            skillId = skill?.id, skillInjected = inject, freshContext = fresh,
        )
        val fallbackTitle = SessionStore.fallbackTitle(if (text.isEmpty()) (doc?.name ?: "") else text, img != null)
        store.ensureSession(sid, fallbackTitle)
        prefs.lastSession = sid
        val history = st.messages + user
        persist(sid, history)
        _state.update {
            it.copy(messages = history, attachment = null,
                title = if (firstTurn) (store.findById(sid)?.title ?: fallbackTitle) else it.title)
        }
        refreshSessions()

        val base = Prompts.prompt(text, doc?.name, doc?.text, img != null)
        val prompt = if (skill != null) Harness.wrapPrompt(base, skill, inject, statusNote()) else base
        runTurn(sid, history, prompt, img, fresh, titleSeed = if (firstTurn) text.ifEmpty { base.take(400) } else null,
            roundCap = skill?.maxRounds ?: MAX_TOOL_ROUNDS)
        return true
    }

    /** Pick (or clear, with null) the skill for this chat. Applies its suggested thinking level. */
    fun pickSkill(skill: Skill?) {
        _state.update { it.copy(activeSkill = skill) }
        skill?.think?.let { prefs.setReasoning(it) }
    }

    /** Unsent text per chat, so switching chats or closing the app never loses a half-written message. */
    fun draftFor(sid: String): String = prefs.draft(sid)
    fun saveDraft(sid: String, text: String) { if (sid.isNotEmpty()) prefs.setDraft(sid, text) }

    fun refreshSkills() {
        viewModelScope.launch(Dispatchers.IO) { skillRegistry.refresh() }
    }

    private fun statusNote(): String {
        val webOn = prefs.web.value
        val filesOn = prefs.files.value && runCatching { FileTools.hasAccess() }.getOrDefault(false)
        return Harness.statusNote(isOnline(), webOn, filesOn)
    }

    private fun isOnline(): Boolean = try {
        val cm = getApplication<Application>().getSystemService(ConnectivityManager::class.java)
        val caps = cm.getNetworkCapabilities(cm.activeNetwork)
        caps != null && caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
    } catch (_: Exception) { false }

    fun stop() {
        stopRequested = true
        approval?.complete(false)
        viewModelScope.launch(Dispatchers.IO) { http.stop() }
    }

    fun answerApproval(allow: Boolean) {
        approval?.complete(allow)
    }

    /** A reply that was stopped part-way: ask the model to pick up where it left off (it still has the partial reply). */
    fun continueReply() {
        val st = _state.value
        val last = st.messages.lastOrNull() ?: return
        if (st.generating || last.isUser || !last.stopped) return
        send(CONTINUE_PROMPT)
    }

    /** Regenerate with a different thinking level; the choice sticks for later messages too. */
    fun retryThinking(deep: Boolean) {
        prefs.setReasoning(if (deep) org.hexagonqwen4.hexa.data.Reasoning.High else org.hexagonqwen4.hexa.data.Reasoning.Off)
        regenerate()
    }

    /** Regenerate the last reply: rewind the engine one turn, then ask again. */
    fun regenerate() {
        val st = _state.value
        if (st.generating) return
        val msgs = st.messages
        val userIdx = msgs.indexOfLast { it.isUser }
        if (userIdx < 0) return
        val user = msgs[userIdx]
        val reply = msgs.getOrNull(userIdx + 1)
        if (user.imagePath != null) { toast("Replies to images can't be regenerated. Send the image again instead."); return }
        val reachedEngine = reply != null && reply.error == null && reply.committed
        val fresh = userIdx == 0 || user.freshContext
        viewModelScope.launch {
            if (!prepareRewind(st.sessionId, userIdx, reachedEngine, fresh)) return@launch
            val history = msgs.subList(0, userIdx + 1).toList()
            persist(st.sessionId, history)
            _state.update { it.copy(messages = history) }
            val base = Prompts.prompt(user.text, user.docName, user.docText, false)
            val skill = skillRegistry.find(user.skillId)
            // Rebuild exactly what the rewound turn sent: the playbook again if that turn carried it.
            val prompt = if (skill != null) Harness.wrapPrompt(base, skill, user.skillInjected || fresh, statusNote()) else base
            runTurn(st.sessionId, history, prompt, null, fresh = fresh || freshContextFor.remove(st.sessionId), titleSeed = null,
                roundCap = skill?.maxRounds ?: MAX_TOOL_ROUNDS)
        }
    }

    /** Edit the last prompt: rewind the engine one turn and put the text back in the composer. */
    fun editLast() {
        val st = _state.value
        if (st.generating) return
        val msgs = st.messages
        val userIdx = msgs.indexOfLast { it.isUser }
        if (userIdx < 0) return
        val user = msgs[userIdx]
        if (user.imagePath != null) { toast("Prompts with images can't be edited. Send a new message instead."); return }
        val reply = msgs.getOrNull(userIdx + 1)
        val reachedEngine = reply != null && reply.error == null && reply.committed
        val fresh = userIdx == 0 || user.freshContext
        viewModelScope.launch {
            if (!prepareRewind(st.sessionId, userIdx, reachedEngine, fresh)) return@launch
            val history = msgs.subList(0, userIdx).toList()
            persist(st.sessionId, history)
            if (fresh && history.isNotEmpty()) freshContextFor.add(st.sessionId)
            _state.update {
                it.copy(messages = history,
                    activeSkill = skillRegistry.find(user.skillId)?.takeIf { s -> s.enabled } ?: it.activeSkill,
                    attachment = if (user.docName != null && user.docText != null)
                        Attachment.Doc(user.docName, user.docText, user.docText.length) else it.attachment)
            }
            _events.tryEmit(UiEvent.FillComposer(user.text))
        }
    }

    /**
     * Rolls the engine's saved context back to before turn [userIdx]. Turn 1 needs nothing: the resend
     * uses reset=true. Returns false (and explains why) when the rewind could not be done.
     */
    private suspend fun prepareRewind(sid: String, userIdx: Int, reachedEngine: Boolean, fresh: Boolean): Boolean {
        // A fresh-context turn resends with reset=true, which wipes the engine's context anyway.
        if (fresh || !reachedEngine) return true
        val r = engine.rewind(sid)
        if (r.ok) return true
        val why = when (r.error) {
            "busy" -> "the engine is busy"
            "engine unreachable" -> "the engine isn't running"
            null -> "unknown error"
            else -> r.error.replace('_', ' ')
        }
        toast("Couldn't rewind this chat ($why).")
        return false
    }

    /** The model forgets this chat's history; the messages stay. The next message starts a fresh context. */
    fun resetContext() {
        val sid = _state.value.sessionId
        if (_state.value.generating) return
        freshContextFor.add(sid)
        _state.update { it.copy(contextResetPending = true) }
        viewModelScope.launch(Dispatchers.IO) {
            engine.localOp {
                http.deleteState(sid)
                http.reset()
            }
            engine.refreshNow()
            refreshSessions()
        }
        toast("Context cleared. Your next message starts fresh.")
    }

    // ------------------------------------------------------------------ engine controls

    fun startModel() {
        val st = _state.value
        val id = if (st.messages.isNotEmpty()) st.sessionId else null
        viewModelScope.launch(Dispatchers.IO) {
            val ok = engine.startEngine(id)
            if (!ok && !engine.ui.value.status.reachable) {
                toast(EngineService.getLastError() ?: "The engine didn't start within 20 seconds. Try again, or start the CLI daemon.")
            }
        }
    }

    fun killModel() {
        if (_state.value.generating) stop()
        viewModelScope.launch(Dispatchers.IO) { engine.killEngine() }
    }

    fun setPrecision(mode: String) = engineCall { http.setMode(mode) }
    fun setMtp(enabled: Boolean) = engineCall { http.setMtp(enabled) }
    fun setLoop(mode: String) {
        prefs.setLoopMode(mode)
        engineCall { http.setLoop(mode) }
    }

    private fun engineCall(block: suspend () -> Unit) {
        if (_state.value.generating) { toast("Wait for the reply to finish first."); return }
        viewModelScope.launch(Dispatchers.IO) {
            engine.localOp { block() }
            engine.refreshNow()
        }
    }

    // ------------------------------------------------------------------ the turn loop

    private fun runTurn(
        sid: String,
        history: List<ChatMessage>,
        prompt: String,
        image: ImageHelper.LoadedImage?,
        fresh: Boolean,
        titleSeed: String?,
        roundCap: Int = MAX_TOOL_ROUNDS,
    ) {
        val ctx = getApplication<Application>()
        val replyId = ids.getAndIncrement()
        stopRequested = false
        _state.update { it.copy(generating = true, generatingSessionId = sid, contextResetPending = false) }
        _live.value = LiveTurn(id = replyId, sessionId = sid)

        val previousTitle = titleJob
        turnJob = viewModelScope.launch(Dispatchers.IO) {
            // A background title request holds the engine; cut it short instead of queueing behind it.
            if (previousTitle?.isActive == true) { http.stop(); previousTitle.join() }
            engine.beginLocalTurn()
            EngineService.setBusyWakeLock(ctx, true)
            var result: TurnResult? = null
            var failure: String? = null
            try {
                // Laptop is using the engine: wait for it, or cut it off.
                if (engine.ui.value.phase == EnginePhase.Serving || engine.ui.value.status.busy) {
                    if (prefs.laptopPolicy.value == LaptopPolicy.Preempt) {
                        http.stop(); delay(350)
                    } else {
                        _live.value = LiveTurn(id = replyId, sessionId = sid, phase = LivePhase.WaitingForLaptop)
                        while (!stopRequested && http.status().busy) delay(700)
                    }
                }
                if (!stopRequested && !engine.ensureServer()) {
                    failure = "The engine isn't running. Open the model panel and tap Start model."
                } else {
                    val webOn = prefs.web.value
                    val filesOn = prefs.files.value && FileTools.hasAccess()
                    val shellOn = prefs.shell.value && ShizukuBridge.isBinderAlive() && ShizukuBridge.isPermissionGranted()
                    val reasoning = prefs.reasoning.value
                    val req = ChatRequest(
                        sessionId = sid,
                        message = prompt,
                        system = if (fresh) buildSystemPrompt(webOn, filesOn, shellOn) else null,
                        imageB64 = image?.rgbBase64, imageW = image?.width ?: 0, imageH = image?.height ?: 0,
                        think = reasoning.think, maxThinkingTokens = reasoning.thinkBudget,
                        reset = fresh, temp = prefs.sampling.value.temp,
                    )
                    val status = Harness.statusNote(isOnline(), webOn, filesOn)
                    val runner = TurnRunner(
                        stream = http::streamChat,
                        executeTool = { call -> AgentTools.execute(call, webOn, filesOn, shellOn) },
                        now = SystemClock::elapsedRealtime,
                        publishMs = PUBLISH_MS,
                        maxRounds = MAX_TOOL_ROUNDS,
                        loadSkill = { name ->
                            // Don't re-send a playbook the engine already holds (picked by chip, or loaded earlier).
                            val held = Harness.skillsInContext(history)
                            val s = skillRegistry.resolve(name)
                            if (s != null && s.id in held) SkillLoad(s.id, s.title, "The ${s.title} skill is already loaded above. Follow it.", s.maxRounds)
                            else skillRegistry.load(name, status)
                        },
                    )
                    result = runner.run(
                        replyId = replyId, sessionId = sid, first = req,
                        isStopped = { stopRequested },
                        askApproval = { req ->
                            val d = CompletableDeferred<Boolean>()
                            approval = d
                            if (!engine.uiVisible) ReplyNotifications.needsApproval(ctx, sid, store.findById(sid)?.title ?: "Hexa", req.title)
                            try { d.await() } finally { approval = null }
                        },
                        onLive = { turn -> _live.value = turn; engine.setLiveTokS(turn.liveTokS) },
                        onStreamLoading = engine::setStreamLoading,
                        roundCap = roundCap,
                    )
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                failure = e.message ?: "Something went wrong while streaming."
            } finally {
                approval = null
                EngineService.setBusyWakeLock(ctx, false)
                engine.endLocalTurn()
            }

            val final = result?.message?.let { m -> if (failure != null) m.copy(error = failure) else m }
                ?: ChatMessage(id = replyId, isUser = false, text = "", stopped = stopRequested && failure == null,
                    committed = false, error = failure)
            val all = history + final
            persist(sid, all) // skipped if the chat was deleted mid-reply
            if (_state.value.sessionId == sid) {
                // A skill the model loaded itself becomes the chat's active skill, visible on the chip.
                val auto = final.loadedSkill?.let { skillRegistry.find(it) }
                _state.update { it.copy(messages = all, activeSkill = it.activeSkill ?: auto) }
            }
            _state.update { it.copy(generating = false, generatingSessionId = null) }
            _live.value = null
            refreshSessions()
            // Long replies often finish with the phone in a pocket: say so, and open the chat on tap.
            if (!engine.uiVisible && !stopRequested) {
                val title = store.findById(sid)?.title ?: "Hexa"
                ReplyNotifications.replyReady(ctx, sid, title, final.text.ifEmpty { final.error ?: "" })
            }

            if (titleSeed != null && final.text.isNotEmpty() && !stopRequested && final.error == null) {
                titleJob = launch { generateTitle(sid, titleSeed, final.text) }
            }
        }
    }

    /** Custom instructions + always-on skills + the on-demand skill index + planning + tool schemas. */
    private fun buildSystemPrompt(web: Boolean, files: Boolean, shell: Boolean): String {
        val custom = if (workspace.isSystemEnabled()) SkillParser.split(workspace.readSystemPrompt()).body else ""
        skillRegistry.refresh()
        val enabled = skillRegistry.enabled()
        return Harness.systemPrompt(custom, enabled.filter { it.always }, enabled.filter { !it.always }, web, files, shell)
    }

    private suspend fun generateTitle(sid: String, seed: String, reply: String) {
        val s = store.findById(sid) ?: return
        if (s.autoTitled) return
        val t = engine.localOp { http.title(seed, reply.take(1200), sid) } ?: return
        if (store.findById(sid)?.autoTitled == true) return
        store.updateTitle(sid, t, true)
        if (_state.value.sessionId == sid) _state.update { it.copy(title = t) }
        refreshSessions()
    }

    private fun toast(msg: String) { _events.tryEmit(UiEvent.Toast(msg)) }

    override fun onCleared() {
        speaker.shutdown()
        super.onCleared()
    }

    companion object {
        const val MAX_TOOL_ROUNDS = Skill.DEFAULT_ROUNDS
        const val PUBLISH_MS = 50L
        const val CONTINUE_PROMPT = "Continue from exactly where you stopped. Don't repeat what you already wrote."
    }
}
