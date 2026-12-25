package org.hexagonqwen4.hexa.chat

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.Locale

/**
 * Read aloud with the phone's own text-to-speech engine, which works offline once a voice is
 * downloaded. One reply at a time; asking for the same reply again stops it.
 */
class Speaker(private val ctx: Context) {
    private var tts: TextToSpeech? = null
    private var ready = false
    private var failed = false
    private var pending: Pair<Long, String>? = null
    @Volatile private var lastUtterance: String? = null

    private val _speaking = MutableStateFlow<Long?>(null)
    /** Id of the message being read, or null. */
    val speaking: StateFlow<Long?> = _speaking.asStateFlow()

    /** Returns false when the phone has no usable text-to-speech engine. */
    fun toggle(id: Long, markdown: String): Boolean {
        if (_speaking.value == id) { stop(); return true }
        if (failed) return false
        val text = ChatText.toSpeech(markdown)
        if (text.isBlank()) return true
        val engine = tts
        if (engine == null) {
            pending = id to text
            tts = TextToSpeech(ctx.applicationContext) { status ->
                ready = status == TextToSpeech.SUCCESS
                failed = !ready
                if (ready) {
                    configure()
                    pending?.let { (pid, ptext) -> speakNow(pid, ptext) }
                } else {
                    _speaking.value = null
                }
                pending = null
            }
            _speaking.value = id
            return true
        }
        if (!ready) { pending = id to text; _speaking.value = id; return true }
        speakNow(id, text)
        return true
    }

    fun stop() {
        pending = null
        tts?.stop()
        _speaking.value = null
    }

    fun shutdown() {
        tts?.shutdown()
        tts = null
        ready = false
    }

    private fun configure() {
        val t = tts ?: return
        val loc = Locale.getDefault()
        if (t.isLanguageAvailable(loc) >= TextToSpeech.LANG_AVAILABLE) t.language = loc
        t.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {}
            override fun onDone(utteranceId: String?) { if (utteranceId == lastUtterance) _speaking.value = null }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) { _speaking.value = null }
            override fun onError(utteranceId: String?, errorCode: Int) { _speaking.value = null }
        })
    }

    private fun speakNow(id: Long, text: String) {
        val t = tts ?: return
        t.stop()
        val parts = ChatText.chunks(text, TextToSpeech.getMaxSpeechInputLength() - 200)
        if (parts.isEmpty()) { _speaking.value = null; return }
        lastUtterance = "hexa_${id}_${parts.lastIndex}"
        _speaking.value = id
        parts.forEachIndexed { i, p ->
            t.speak(p, if (i == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD, null, "hexa_${id}_$i")
        }
    }
}
