package org.hexagonqwen4.hexa

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.hexagonqwen4.hexa.data.ChatRequest
import org.hexagonqwen4.hexa.data.HexaHttp
import org.hexagonqwen4.hexa.data.StreamEvent
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.net.InetSocketAddress

/** Exercises the real HTTP/SSE client against a fake HEXA-SRV speaking the documented wire format. */
class HexaHttpTest {
    private lateinit var server: HttpServer
    private lateinit var http: HexaHttp
    @Volatile private var lastChatBody = ""

    @Before fun start() {
        server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/v1/status") { ex ->
            val b = """{"ok":true,"loaded":true,"loading":false,"busy":false,"mode":"4bit","tok_s":12.51,"pos":4210,"max_seq":131072,
                "mem_avail_mb":3300,"dflash2_ready":true,"dflash2_accept_pct":62.9,"k_eff":6.96,"dense_ms":27.99,"moe_t2c_ms":26.19}""".toByteArray()
            ex.sendResponseHeaders(200, b.size.toLong()); ex.responseBody.use { it.write(b) }
        }
        server.createContext("/v1/chat") { ex ->
            lastChatBody = ex.requestBody.bufferedReader().readText()
            val msg = JSONObject(lastChatBody).getString("message")
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.sendResponseHeaders(200, 0)
            ex.responseBody.use { os ->
                fun ev(s: String) { os.write("data: $s\n\n".toByteArray()); os.flush() }
                when (msg) {
                    "busy" -> ev("""{"error":"busy"}""")
                    "tool" -> {
                        ev("""{"status":"prefill","done":0,"total":120}""")
                        ev("""{"tc":"<function=web_search>\n<parameter=query>\nweather\n</parameter>\n</function>"}""")
                        ev("""{"tc_end":true}""")
                        ev("""{"done":true,"tokens":9,"tok_s":11.0,"pos":200,"mem_avail_mb":3000}""")
                    }
                    "cut" -> ev("""{"t":"partial"}""") // connection closes without done
                    else -> {
                        ev("""{"status":"loading"}""")
                        ev("""{"status":"prefill","done":64,"total":128}""")
                        ev("""{"think":"Let me think"}""")
                        ev("""{"t":"Hello"}""")
                        ev("""{"t":" world"}""")
                        ev("""{"done":true,"tokens":2,"tok_s":12.5,"pos":140,"mem_avail_mb":3100,"loop_mode":"off","loop_t_avg":0}""")
                        ev("""{"t":"after done is ignored"}""")
                    }
                }
            }
        }
        server.createContext("/v1/state/rewind") { ex ->
            val id = JSONObject(ex.requestBody.bufferedReader().readText()).getString("id")
            val (code, b) = if (id == "ok") 200 to """{"rewound":true,"pos":120,"reset":false,"ms":3.1}""" else 409 to """{"rewound":false,"error":"epoch_mismatch"}"""
            val bytes = b.toByteArray(); ex.sendResponseHeaders(code, bytes.size.toLong()); ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        http = HexaHttp("http://127.0.0.1:${server.address.port}")
    }

    @After fun stop() = server.stop(0)

    @Test fun statusParses() = runBlocking {
        val st = http.status()
        assertTrue(st.reachable); assertTrue(st.loaded)
        assertEquals(4210, st.pos); assertEquals(62.9, st.dflash2AcceptPct, 1e-9); assertEquals(27.99 + 26.19, st.stageTotalMs, 1e-9)
    }

    @Test fun offlineWhenNothingListens() = runBlocking {
        val st = HexaHttp("http://127.0.0.1:1").status(500)
        assertFalse(st.reachable)
    }

    @Test fun streamsAReplyAndStopsAtDone() = runBlocking {
        val evs = http.streamChat(ChatRequest(sessionId = "s_9", message = "hi", think = true, maxThinkingTokens = 1024)).toList()
        assertEquals(StreamEvent.Status("loading"), evs[0])
        assertEquals(StreamEvent.Prefill(64, 128), evs[1])
        assertEquals(StreamEvent.Think("Let me think"), evs[2])
        assertEquals(listOf("Hello", " world"), evs.filterIsInstance<StreamEvent.Text>().map { it.chunk })
        assertTrue(evs.last() is StreamEvent.Done)
        val body = JSONObject(lastChatBody)
        assertEquals("s_9", body.getString("session_id")); assertEquals(1024, body.getInt("max_thinking_tokens"))
    }

    @Test fun toolCallsArriveAsChunksThenEnd() = runBlocking {
        val evs = http.streamChat(ChatRequest(sessionId = "s", message = "tool")).toList()
        val chunk = evs.filterIsInstance<StreamEvent.ToolChunk>().single().chunk
        val call = AgentTools.parseCall(chunk)!!
        assertEquals("web_search", call.name); assertEquals("weather", call.param("query"))
        assertTrue(evs.contains(StreamEvent.ToolEnd))
    }

    @Test fun engineErrorsAreReadable() = runBlocking {
        val evs = http.streamChat(ChatRequest(sessionId = "s", message = "busy")).toList()
        val e = evs.single() as StreamEvent.Error
        assertTrue(e.message.contains("busy"))
    }

    @Test fun cutStreamStillEnds() = runBlocking {
        val evs = http.streamChat(ChatRequest(sessionId = "s", message = "cut")).toList()
        assertEquals(StreamEvent.Text("partial"), evs[0])
        assertTrue(evs.last() is StreamEvent.Done)
    }

    @Test fun rewindReportsOutcome() = runBlocking {
        assertTrue(http.rewind("ok").ok)
        val bad = http.rewind("bad")
        assertFalse(bad.ok); assertEquals("epoch_mismatch", bad.error)
        assertEquals("engine unreachable", HexaHttp("http://127.0.0.1:1").rewind("x").error)
    }
}
