package org.hexagonqwen4.hexa.ui.chat

import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext

/**
 * Dictation into the composer. Prefers the phone's on-device recognizer (no network needed, so it
 * works on a plane); falls back to the default recognizer asked to stay offline.
 */
class VoiceInput(private val ctx: Context) {
    var listening by mutableStateOf(false)
        private set
    /** 0..1 microphone level for the listening animation. */
    var level by mutableFloatStateOf(0f)
        private set
    private var rec: SpeechRecognizer? = null

    /** Asked once: it's a package query, too slow to repeat on every recomposition. */
    val available: Boolean by lazy {
        runCatching {
            SpeechRecognizer.isRecognitionAvailable(ctx) ||
                (Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx))
        }.getOrDefault(false)
    }

    /** Set when the on-device recognizer lacks this language; later tries go straight to the default one. */
    private var skipOnDevice = false

    /** [onText] gets live partial text (final = false) and the finished text (final = true). [onError] gets a readable reason. */
    fun start(onText: (String, Boolean) -> Unit, onError: (String) -> Unit) {
        if (listening) return
        val onDevice = !skipOnDevice && Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)
        val r = try {
            if (onDevice) {
                SpeechRecognizer.createOnDeviceSpeechRecognizer(ctx)
            } else {
                SpeechRecognizer.createSpeechRecognizer(ctx)
            }
        } catch (e: Exception) {
            onError("Voice input isn't available on this phone."); return
        }
        rec?.destroy()
        rec = r
        r.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) { level = ((rmsdB + 2f) / 12f).coerceIn(0f, 1f) }
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() { level = 0f }
            override fun onError(error: Int) {
                listening = false
                level = 0f
                // The on-device engine has no pack for this language: try the phone's default recognizer once.
                if (onDevice && (error == ERROR_LANGUAGE_NOT_SUPPORTED || error == ERROR_LANGUAGE_UNAVAILABLE)) {
                    skipOnDevice = true
                    start(onText, onError)
                    return
                }
                onError(when (error) {
                    SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Didn't catch that. Tap the mic and try again."
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Hexa needs microphone access for voice input."
                    SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT, SpeechRecognizer.ERROR_SERVER ->
                        "Voice input needs the offline speech pack. Download it in your phone's speech settings."
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Voice input is busy. Try again in a moment."
                    ERROR_LANGUAGE_NOT_SUPPORTED, ERROR_LANGUAGE_UNAVAILABLE ->
                        "Your phone has no offline speech pack for this language. Add one in its speech settings."
                    else -> "Voice input stopped (error $error)."
                })
            }
            override fun onResults(results: Bundle?) {
                listening = false
                level = 0f
                best(results)?.let { onText(it, true) }
            }
            override fun onPartialResults(partialResults: Bundle?) { best(partialResults)?.let { onText(it, false) } }
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            .putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            .putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 2500L)
        try {
            r.startListening(intent)
            listening = true
        } catch (e: Exception) {
            onError("Voice input couldn't start.")
        }
    }

    fun stop() { rec?.stopListening() }

    fun destroy() {
        rec?.destroy()
        rec = null
        listening = false
    }

    private companion object {
        // SpeechRecognizer constants added in API 31, inlined so older SDK stubs aren't needed.
        const val ERROR_LANGUAGE_NOT_SUPPORTED = 12
        const val ERROR_LANGUAGE_UNAVAILABLE = 13
    }

    private fun best(b: Bundle?): String? =
        b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.takeIf { it.isNotBlank() }
}

@Composable
fun rememberVoiceInput(): VoiceInput {
    val ctx = LocalContext.current
    val v = remember { VoiceInput(ctx.applicationContext) }
    DisposableEffect(v) { onDispose { v.destroy() } }
    return v
}
