package org.hexagonqwen4.hexa

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import org.hexagonqwen4.hexa.chat.LiveTurn
import org.hexagonqwen4.hexa.chat.TurnRunner
import org.hexagonqwen4.hexa.data.ChatRequest
import org.hexagonqwen4.hexa.data.StreamEvent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TurnRunnerTest {
    private var clock = 1_000L
    private val requests = ArrayList<ChatRequest>()
    private val lives = ArrayList<LiveTurn>()

    private fun done(tokens: Int = 5, tokS: Double = 12.0) = StreamEvent.Done(tokens, tokS, 100, 3000, "off", 0.0)
    private fun call(name: String, vararg p: Pair<String, String>) =
        "<function=$name>\n" + p.joinToString("") { "<parameter=${it.first}>\n${it.second}\n</parameter>\n" } + "</function>"

    /** Each request consumes the next scripted round. The clock advances 10 ms per event. */
    private fun engine(vararg rounds: List<StreamEvent>): (ChatRequest) -> Flow<StreamEvent> {
        var i = 0
        return { req ->
            requests += req
            val evs = rounds.getOrElse(i++) { listOf(done()) }
            flow { for (e in evs) { clock += if (e is StreamEvent.Think && clock < 1_100L) 2_000 else 10; emit(e) } }
        }
    }

    private fun runner(stream: (ChatRequest) -> Flow<StreamEvent>, tool: (AgentTools.ToolCall) -> String = { "ok" }, maxRounds: Int = 6) =
        TurnRunner(stream, tool, now = { clock }, publishMs = 50, maxRounds = maxRounds)

    private val first = ChatRequest(sessionId = "s1", message = "hello", system = "SYS", reset = true)

    @Test fun plainReplyWithThinking() = runBlocking {
        val r = runner(engine(listOf(
            StreamEvent.Status("prefill"), StreamEvent.Prefill(100, 200),
            StreamEvent.Think("Hmm"), StreamEvent.Think(" ok"), StreamEvent.Text("Hi"), StreamEvent.Text(" there"), done(7, 11.5),
        ))).run(9, "s1", first, { false }, { true }, { lives += it })
        assertEquals("Hi there", r.message.text)
        assertEquals("Hmm ok", r.message.think)
        assertTrue(r.message.thinkMs > 0)
        assertTrue(r.reachedDone && r.message.committed)
        assertEquals(11.5, r.message.tokS, 1e-9)
        assertTrue(r.message.prefillTokS > 0)
        assertNull(r.message.error)
        assertEquals(1, requests.size)
        assertTrue(lives.isNotEmpty())
    }

    @Test fun toolCallRoundTrip() = runBlocking {
        var executed: String? = null
        val r = runner(
            engine(
                listOf(StreamEvent.Text("Checking."), StreamEvent.ToolChunk(call("web_search", "query" to "weather sg")), StreamEvent.ToolEnd, done()),
                listOf(StreamEvent.Text("It is sunny."), done()),
            ),
            tool = { c -> executed = c.param("query"); "sunny 31C" },
        ).run(9, "s1", first, { false }, { true }, { lives += it })
        assertEquals("weather sg", executed)
        assertEquals(2, requests.size)
        val second = requests[1]
        assertEquals("tool", second.role); assertEquals("sunny 31C", second.message)
        assertNull(second.system); assertFalse(second.reset)
        assertEquals("Checking.\n\nIt is sunny.", r.message.text)
        assertEquals("Web search: weather sg", r.message.tools.single().label)
        assertEquals("sunny 31C", r.message.tools.single().result)
    }

    @Test fun deniedApprovalIsReportedToTheModel() = runBlocking {
        var asked = 0
        var ran = false
        val r = runner(
            engine(
                listOf(StreamEvent.ToolChunk(call("write_file", "path" to "Documents/a.md", "content" to "x")), StreamEvent.ToolEnd, done()),
                listOf(StreamEvent.Text("Okay, I won't."), done()),
            ),
            tool = { ran = true; "written" },
        ).run(9, "s1", first, { false }, { asked++; false }, { lives += it })
        assertEquals(1, asked)
        assertFalse(ran)
        assertEquals("User denied this action.", requests[1].message)
        assertTrue(r.message.tools.single().denied)
        assertTrue(lives.any { it.approval != null })
    }

    @Test fun readOnlyToolsSkipApproval() = runBlocking {
        var asked = 0
        runner(engine(listOf(StreamEvent.ToolChunk(call("shell", "command" to "dumpsys battery")), StreamEvent.ToolEnd, done())))
            .run(9, "s1", first, { false }, { asked++; true }, { })
        assertEquals(0, asked)
    }

    @Test fun stopEndsTheTurnAfterTheCurrentRound() = runBlocking {
        var stopped = false
        val r = runner(engine(listOf(StreamEvent.Text("par"), StreamEvent.ToolChunk(call("web_search", "query" to "x")), StreamEvent.ToolEnd, done())))
            .run(9, "s1", first, { stopped }, { true }, { if (it.text.isNotEmpty()) stopped = true })
        assertEquals(1, requests.size)
        assertTrue(r.message.stopped)
        assertTrue(r.message.committed)
    }

    @Test fun errorsBeforeDoneAreShownAndNotCommitted() = runBlocking {
        val r = runner(engine(listOf(StreamEvent.Error("The engine is busy with another request."))))
            .run(9, "s1", first, { false }, { true }, { })
        assertEquals("The engine is busy with another request.", r.message.error)
        assertFalse(r.message.committed)
        assertFalse(r.message.stopped)
    }

    @Test fun publishesAreThrottled() = runBlocking {
        val many = (1..200).map { StreamEvent.Text("x") } + done()
        var n = 0
        // 200 events * 10 ms = 2 s of stream at 50 ms cadence => about 40 publishes, never 200.
        runner(engine(many)).run(9, "s1", first, { false }, { true }, { n++ })
        assertTrue("published $n times", n in 30..60)
    }

    @Test fun toolLoopIsCapped() = runBlocking {
        val loop = listOf(StreamEvent.ToolChunk(call("web_search", "query" to "again")), StreamEvent.ToolEnd, done())
        runner(engine(*Array(10) { loop }), maxRounds = 3).run(9, "s1", first, { false }, { true }, { })
        assertEquals(3, requests.size)
    }
}
