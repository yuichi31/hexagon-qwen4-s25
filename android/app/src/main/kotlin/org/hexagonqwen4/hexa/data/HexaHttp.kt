package org.hexagonqwen4.hexa.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets

/**
 * Thin HTTP/1.1 + SSE transport for HEXA-SRV on 127.0.0.1:8765.
 * The engine itself is a black box: this class only speaks its documented endpoints.
 */
class HexaHttp(private val baseUrl: String = "http://127.0.0.1:8765") {

    suspend fun status(timeoutMs: Int = 2000): EngineStatus = withContext(Dispatchers.IO) {
        try {
            val body = get("/v1/status", timeoutMs) ?: return@withContext EngineStatus.Offline
            EngineStatus.parse(body)
        } catch (_: Exception) {
            EngineStatus.Offline
        }
    }

    suspend fun post(path: String, json: String = "{}", readTimeoutMs: Int = 5000): JSONObject? =
        withContext(Dispatchers.IO) { postBlocking(path, json, readTimeoutMs) }

    suspend fun stop() { post("/v1/stop", "{}", 3000) }
    suspend fun reset() { post("/v1/reset", "{}", 4000) }
    suspend fun unload(): Boolean = post("/v1/unload", "{}", 20000)?.optBoolean("unloaded", false) == true

    /** /v1/state/load loads the model first when it is cold, so it doubles as "start the model". */
    suspend fun loadState(id: String, readTimeoutMs: Int = 240_000): Boolean =
        post("/v1/state/load", "{\"id\":${JSONObject.quote(id)}}", readTimeoutMs)?.optBoolean("loaded", false) == true

    suspend fun deleteState(id: String): Boolean =
        post("/v1/state/delete", "{\"id\":${JSONObject.quote(id)}}", 5000)?.optBoolean("deleted", false) == true

    suspend fun rewind(id: String): RewindResult = withContext(Dispatchers.IO) {
        val (code, body) = postRaw("/v1/state/rewind", "{\"id\":${JSONObject.quote(id)}}", 30_000)
        if (body == null) return@withContext RewindResult(false, false, "engine unreachable")
        val j = try { JSONObject(body) } catch (_: Exception) { null }
        if (code == 200 && j?.optBoolean("rewound", false) == true) {
            RewindResult(true, j.optBoolean("reset", false), null)
        } else {
            RewindResult(false, false, j?.optString("error", "rewind failed") ?: "rewind failed")
        }
    }

    suspend fun title(user: String, assistant: String, restoreId: String): String? {
        val body = "{\"restore_id\":${JSONObject.quote(restoreId)},\"user\":${JSONObject.quote(user)}," +
            "\"assistant\":${JSONObject.quote(assistant)}}"
        val r = post("/v1/title", body, 25_000) ?: return null
        if (!r.optBoolean("ok", false)) return null
        return r.optString("title", "").trim().ifEmpty { null }
    }

    suspend fun setMtp(enabled: Boolean) { post("/v1/mtp", "{\"enabled\":$enabled}") }
    suspend fun setMode(mode: String) { post("/v1/mode", "{\"mode\":${JSONObject.quote(mode)}}", 10_000) }
    suspend fun setLoop(mode: String) { post("/v1/loop", "{\"mode\":${JSONObject.quote(mode)}}") }

    /**
     * Streams POST /v1/chat. Runs on IO; events are emitted in arrival order. The stream ends after
     * the engine's `done` event (POST /v1/stop makes the engine send it early).
     */
    fun streamChat(req: ChatRequest): Flow<StreamEvent> = flow {
        val payload = req.toJson().toByteArray(StandardCharsets.UTF_8)
        val conn = (URL("$baseUrl/v1/chat").openConnection() as HttpURLConnection)
        try {
            conn.requestMethod = "POST"
            conn.connectTimeout = 3000
            conn.readTimeout = 0
            conn.doOutput = true
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            conn.setRequestProperty("Accept", "text/event-stream")
            conn.setFixedLengthStreamingMode(payload.size)
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            if (code != 200) {
                emit(StreamEvent.Error(if (code == 409) "The engine is busy with another request." else "Engine returned HTTP $code."))
                return@flow
            }
            var gotDone = false
            BufferedReader(InputStreamReader(conn.inputStream, StandardCharsets.UTF_8), 8192).use { br ->
                while (true) {
                    val line = br.readLine() ?: break
                    for (ev in SseParser.parse(line)) {
                        emit(ev)
                        if (ev is StreamEvent.Error) return@flow
                        if (ev is StreamEvent.Done) gotDone = true
                    }
                    if (gotDone) break
                }
            }
            if (!gotDone) emit(StreamEvent.Done(0, 0.0, 0, 0, "off", 0.0))
        } catch (e: java.io.IOException) {
            // Only transport failures land here; collector exceptions and cancellation pass through.
            emit(StreamEvent.Error("Lost connection to the engine."))
        } finally {
            conn.disconnect()
        }
    }.flowOn(Dispatchers.IO)

    // ---------------------------------------------------------------------------------------

    private fun get(path: String, timeoutMs: Int): String? {
        val conn = URL(baseUrl + path).openConnection() as HttpURLConnection
        return try {
            conn.requestMethod = "GET"
            conn.connectTimeout = minOf(timeoutMs, 1200)
            conn.readTimeout = timeoutMs
            if (conn.responseCode != 200) null
            else conn.inputStream.bufferedReader(StandardCharsets.UTF_8).use { it.readText() }
        } finally {
            conn.disconnect()
        }
    }

    private fun postBlocking(path: String, json: String, readTimeoutMs: Int): JSONObject? {
        val (code, body) = postRaw(path, json, readTimeoutMs)
        if (code != 200 || body == null) return null
        return try { JSONObject(body) } catch (_: Exception) { null }
    }

    private fun postRaw(path: String, json: String, readTimeoutMs: Int): Pair<Int, String?> {
        var conn: HttpURLConnection? = null
        return try {
            conn = URL(baseUrl + path).openConnection() as HttpURLConnection
            conn.requestMethod = "POST"
            conn.connectTimeout = 1500
            conn.readTimeout = readTimeoutMs
            conn.doOutput = true
            val bytes = json.toByteArray(StandardCharsets.UTF_8)
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            conn.setFixedLengthStreamingMode(bytes.size)
            conn.outputStream.use { it.write(bytes) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader(StandardCharsets.UTF_8)?.use { it.readText() }
            code to (body ?: "")
        } catch (_: Exception) {
            -1 to null
        } finally {
            conn?.disconnect()
        }
    }
}
