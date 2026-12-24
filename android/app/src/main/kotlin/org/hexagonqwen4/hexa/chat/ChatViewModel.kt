package org.hexagonqwen4.hexa.chat

import android.app.Application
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

    init {
        val saved = prefs.lastSession
        val target = store.findById(saved) ?: store.listActive().firstOrNull()
        if (target != null) openSession(target.id, preload = false) else openDraft()
        refreshSessions()
        engine.startService()
    }

    // ------------------------------------------------------------------ sessions

    fun refreshSessions() {
        val active = store.listActive().map { it.toRow(false) }
        val archived = store.listArchived().map { it.toRow(true) }
        _sessions.value = active + archived
    }

    private fun SessionStore.Session.toRow(arch: Boolean) =
        SessionRow(id, title ?: "Chat", updatedAt, arch, store.hasCheckpoint(id))

    fun newChat() {
        if (_state.value.messages.isEmpty() && store.findById(_state.value.sessionId) == null) return
        openDraft()
    }

    private fun openDraft() {
        val id = store.newDraftId()
        prefs.lastSession = ""
        _state.update {
            it.copy(sessionId = id, title = "New chat", messages = emptyList(), attachment = null,
                contextResetPending = false)
        }
    }

    fun selectSession(id: String) {
        if (id == _state.value.sessionId) return
        openSession(id, preload = true)
    }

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
                contextResetPending = id in freshContextFor)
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
        val text = rawText.trim()
        val att = st.attachment
        if (text.isEmpty() && att == null) return false

        val img = (att as? Attachment.Image)?.img
        val doc = att as? Attachment.Doc
        val sid = st.sessionId
        val firstTurn = st.messages.isEmpty()
        val user = ChatMessage(
            id = ids.getAndIncrement(), isUser = true, text = text,
            imagePath = img?.thumbPath, docName = doc?.name, docText = doc?.text,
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

        val fresh = firstTurn || freshContextFor.remove(sid)
        val prompt = Prompts.prompt(text, doc?.name, doc?.text, img != null)
        runTurn(sid, history, prompt, img, fresh, titleSeed = if (firstTurn) text.ifEmpty { prompt.take(400) } else null)
        return true
    }

    fun stop() {
        stopRequested = true
        approval?.complete(false)
        viewModelScope.launch(Dispatchers.IO) { http.stop() }
    }

    fun answerApproval(allow: Boolean) {
        approval?.complete(allow)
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
        viewModelScope.launch {
            if (!prepareRewind(st.sessionId, userIdx, reachedEngine)) return@launch
            val history = msgs.subList(0, userIdx + 1).toList()
            persist(st.sessionId, history)
            _state.update { it.copy(messages = history) }
            val prompt = Prompts.prompt(user.text, user.docName, user.docText, false)
            runTurn(st.sessionId, history, prompt, null, fresh = userIdx == 0 || freshContextFor.remove(st.sessionId), titleSeed = null)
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
        viewModelScope.launch {
            if (!prepareRewind(st.sessionId, userIdx, reachedEngine)) return@launch
            val history = msgs.subList(0, userIdx).toList()
            persist(st.sessionId, history)
            _state.update {
                it.copy(messages = history,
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
    private suspend fun prepareRewind(sid: String, userIdx: Int, reachedEngine: Boolean): Boolean {
        if (userIdx == 0 || !reachedEngine) return true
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
            if (!ok && !engine.ui.value.status.reachable) toast("The engine didn't start. Is libhexa_engine.so in the APK?")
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
                        system = if (fresh) AgentTools.composeSystemPrompt(workspace.buildEffectiveSystemPrompt(), webOn, filesOn, shellOn) else null,
                        imageB64 = image?.rgbBase64, imageW = image?.width ?: 0, imageH = image?.height ?: 0,
                        think = reasoning.think, maxThinkingTokens = reasoning.thinkBudget,
                        reset = fresh, temp = prefs.sampling.value.temp,
                    )
                    val runner = TurnRunner(
                        stream = http::streamChat,
                        executeTool = { call -> AgentTools.execute(call, webOn, filesOn, shellOn) },
                        now = SystemClock::elapsedRealtime,
                        publishMs = PUBLISH_MS,
                        maxRounds = MAX_TOOL_ROUNDS,
                    )
                    result = runner.run(
                        replyId = replyId, sessionId = sid, first = req,
                        isStopped = { stopRequested },
                        askApproval = { _ ->
                            val d = CompletableDeferred<Boolean>()
                            approval = d
                            try { d.await() } finally { approval = null }
                        },
                        onLive = { turn -> _live.value = turn; engine.setLiveTokS(turn.liveTokS) },
                        onStreamLoading = engine::setStreamLoading,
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
            if (_state.value.sessionId == sid) _state.update { it.copy(messages = all) }
            _state.update { it.copy(generating = false, generatingSessionId = null) }
            _live.value = null
            refreshSessions()

            if (titleSeed != null && final.text.isNotEmpty() && !stopRequested && final.error == null) {
                titleJob = launch { generateTitle(sid, titleSeed, final.text) }
            }
        }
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

    companion object {
        const val MAX_TOOL_ROUNDS = 6
        const val PUBLISH_MS = 50L
    }
}
