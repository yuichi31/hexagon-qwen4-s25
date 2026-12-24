package org.hexagonqwen4.hexa.data

import androidx.compose.runtime.Immutable
import org.json.JSONObject

/** Snapshot of GET /v1/status. Every field has a safe default so an older engine still parses. */
@Immutable
data class EngineStatus(
    val reachable: Boolean = false,
    val loaded: Boolean = false,
    val loading: Boolean = false,
    val busy: Boolean = false,
    val mode: String = "4bit",
    val tokS: Double = 0.0,
    val pos: Int = 0,
    val maxSeq: Int = 131072,
    val memAvailMb: Long = 0,
    val cacheHit: Double = 0.0,
    val mtp: Boolean = false,
    val npuReady: Boolean = false,
    val visionReady: Boolean = false,
    val qsaActive: Boolean = false,
    val loopAvailable: Boolean = false,
    val loopMode: String = "off",
    val stateId: String = "",
    val dflash2Ready: Boolean = false,
    val dflash2VerifyM: Int = 0,
    val dflash2AcceptPct: Double = 0.0,
    val kEff: Double = 0.0,
    val denseMs: Double = 0.0,
    val moeNpuMs: Double = 0.0,
    val moeT2cMs: Double = 0.0,
    val moeIowMs: Double = 0.0,
    val lmHeadMs: Double = 0.0,
    val draftMs: Double = 0.0,
    val laStateMs: Double = 0.0,
    val otherMs: Double = 0.0,
) {
    /** Sum of the per-stage decode timings the engine reports for the last turn (ms per token). */
    val stageTotalMs: Double
        get() = denseMs + moeNpuMs + moeT2cMs + moeIowMs + lmHeadMs + draftMs + otherMs

    companion object {
        val Offline = EngineStatus()

        fun parse(body: String): EngineStatus {
            val j = JSONObject(body)
            return EngineStatus(
                reachable = true,
                loaded = j.optBoolean("loaded", false),
                loading = j.optBoolean("loading", false),
                busy = j.optBoolean("busy", false),
                mode = j.optString("mode", "4bit"),
                tokS = j.optDouble("tok_s", 0.0).finite(),
                pos = j.optInt("pos", 0),
                maxSeq = j.optInt("max_seq", 131072).coerceAtLeast(1),
                memAvailMb = j.optLong("mem_avail_mb", 0),
                cacheHit = j.optDouble("cache_hit", 0.0).finite(),
                mtp = j.optBoolean("mtp", false),
                npuReady = j.optBoolean("npu_ready", false),
                visionReady = j.optBoolean("vision_ready", false),
                qsaActive = j.optBoolean("qsa_active", false),
                loopAvailable = j.optBoolean("loop_available", false),
                loopMode = j.optString("loop_mode", "off").ifEmpty { "off" },
                stateId = j.optString("state_id", ""),
                dflash2Ready = j.optBoolean("dflash2_ready", false),
                dflash2VerifyM = j.optInt("dflash2_verify_m", 0),
                dflash2AcceptPct = j.optDouble("dflash2_accept_pct", 0.0).finite(),
                kEff = j.optDouble("k_eff", 0.0).finite(),
                denseMs = j.optDouble("dense_ms", 0.0).finite(),
                moeNpuMs = j.optDouble("moe_npu_ms", 0.0).finite(),
                moeT2cMs = j.optDouble("moe_t2c_ms", 0.0).finite(),
                moeIowMs = j.optDouble("moe_iow_ms", 0.0).finite(),
                lmHeadMs = j.optDouble("lm_head_ms", 0.0).finite(),
                draftMs = j.optDouble("draft_ms", 0.0).finite(),
                laStateMs = j.optDouble("la_state_ms", 0.0).finite(),
                otherMs = j.optDouble("other_ms", 0.0).finite(),
            )
        }

        private fun Double.finite(): Double = if (isNaN() || isInfinite()) 0.0 else this
    }
}

/** One parsed `data:` line of the POST /v1/chat SSE stream. */
sealed interface StreamEvent {
    data class Status(val name: String) : StreamEvent
    data class Prefill(val done: Int, val total: Int) : StreamEvent
    data class Think(val chunk: String) : StreamEvent
    data class Text(val chunk: String) : StreamEvent
    data class ToolChunk(val chunk: String) : StreamEvent
    data object ToolEnd : StreamEvent
    data class Done(
        val tokens: Int,
        val tokS: Double,
        val pos: Int,
        val memAvailMb: Long,
        val loopMode: String,
        val loopTAvg: Double,
    ) : StreamEvent
    data class Error(val message: String) : StreamEvent
}

/** Body of POST /v1/chat. Mirrors what the legacy Java client sent, plus the thinking budget. */
data class ChatRequest(
    val sessionId: String,
    val message: String,
    val role: String = "user",
    val system: String? = null,
    val imageB64: String? = null,
    val imageW: Int = 0,
    val imageH: Int = 0,
    val think: Boolean = false,
    val maxThinkingTokens: Int = 0,
    val reset: Boolean = false,
    val temp: Float = 0.6f,
    val maxTokens: Int = 0,
) {
    fun toJson(): String {
        val hasImage = imageB64 != null && imageW >= 32 && imageH >= 32
        val sb = StringBuilder(message.length + (system?.length ?: 0) + (imageB64?.length ?: 0) + 320)
        sb.append("{\"think\":").append(think)
            .append(",\"reset\":").append(reset)
            .append(",\"temp\":").append(String.format(java.util.Locale.US, "%.2f", temp))
            .append(",\"max_tokens\":").append(maxTokens)
        if (think && maxThinkingTokens > 0) sb.append(",\"max_thinking_tokens\":").append(maxThinkingTokens)
        if (sessionId.isNotEmpty()) sb.append(",\"session_id\":").append(JSONObject.quote(sessionId))
        if (role.isNotEmpty() && role != "user") sb.append(",\"role\":").append(JSONObject.quote(role))
        if (hasImage) sb.append(",\"image_w\":").append(imageW).append(",\"image_h\":").append(imageH)
        if (!system.isNullOrEmpty()) sb.append(",\"system\":").append(JSONObject.quote(system))
        sb.append(",\"message\":").append(JSONObject.quote(message))
        if (hasImage) sb.append(",\"image_b64\":\"").append(imageB64).append('"')
        sb.append('}')
        return sb.toString()
    }
}

data class RewindResult(val ok: Boolean, val wasReset: Boolean, val error: String?)

/** Parses one SSE `data:` payload into zero or more events, in the order the legacy client handled them. */
object SseParser {
    fun friendlyError(code: String): String = when (code) {
        "busy" -> "The engine is busy with another request. Try again in a moment."
        "load_failed" -> "The model couldn't load. Check that the weights are in /data/local/tmp/qwen4."
        "missing message" -> "The message was empty."
        "" -> "The engine reported an error."
        else -> "The engine reported an error: ${code.replace('_', ' ')}."
    }

    fun parse(line: String): List<StreamEvent> {
        if (!line.startsWith("data:")) return emptyList()
        val payload = line.substring(5).trim()
        if (payload.isEmpty() || payload == "[DONE]") return emptyList()
        val ev = try { JSONObject(payload) } catch (_: Exception) { return emptyList() }
        if (ev.has("error")) return listOf(StreamEvent.Error(friendlyError(ev.optString("error", ""))))
        val out = ArrayList<StreamEvent>(2)
        if (ev.has("status")) {
            val st = ev.optString("status", "")
            if (st == "prefill" && ev.has("total")) {
                out += StreamEvent.Prefill(ev.optInt("done", 0), ev.optInt("total", 0))
            } else if (st.isNotEmpty()) {
                out += StreamEvent.Status(st)
            }
        }
        if (ev.has("think")) out += StreamEvent.Think(ev.optString("think", ""))
        if (ev.has("tc")) out += StreamEvent.ToolChunk(ev.optString("tc", ""))
        if (ev.optBoolean("tc_end", false)) out += StreamEvent.ToolEnd
        if (ev.has("t")) out += StreamEvent.Text(ev.optString("t", ""))
        if (ev.optBoolean("done", false)) {
            out += StreamEvent.Done(
                tokens = ev.optInt("tokens", 0),
                tokS = ev.optDouble("tok_s", 0.0).let { if (it.isNaN()) 0.0 else it },
                pos = ev.optInt("pos", 0),
                memAvailMb = ev.optLong("mem_avail_mb", 0),
                loopMode = ev.optString("loop_mode", "off"),
                loopTAvg = ev.optDouble("loop_t_avg", 0.0).let { if (it.isNaN()) 0.0 else it },
            )
        }
        return out
    }
}
