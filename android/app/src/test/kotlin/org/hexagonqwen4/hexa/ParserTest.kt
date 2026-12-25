package org.hexagonqwen4.hexa

import org.hexagonqwen4.hexa.chat.Prompts
import org.hexagonqwen4.hexa.data.ChatRequest
import org.hexagonqwen4.hexa.data.SseParser
import org.hexagonqwen4.hexa.data.StreamEvent
import org.hexagonqwen4.hexa.ui.markdown.Inline
import org.hexagonqwen4.hexa.ui.markdown.InlineParser
import org.hexagonqwen4.hexa.ui.markdown.MarkdownParser
import org.hexagonqwen4.hexa.ui.markdown.MdBlock
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownParserTest {
    @Test fun headingsParagraphsAndRules() {
        val b = MarkdownParser.parse("# Title\n\nHello **world**\nsecond line\n\n---\n## Sub")
        assertEquals(MdBlock.Heading(1, "Title"), b[0])
        assertEquals(MdBlock.Paragraph("Hello **world**\nsecond line"), b[1])
        assertEquals(MdBlock.Rule, b[2])
        assertEquals(MdBlock.Heading(2, "Sub"), b[3])
    }

    @Test fun closedAndStreamingCodeFences() {
        val closed = MarkdownParser.parse("Intro\n```kotlin\nval x = 1\n\nval y = 2\n```\nAfter")
        assertEquals(MdBlock.Paragraph("Intro"), closed[0])
        assertEquals(MdBlock.Code("kotlin", "val x = 1\n\nval y = 2", true), closed[1])
        assertEquals(MdBlock.Paragraph("After"), closed[2])
        // Mid-stream: no closing fence yet -> still a code block, never raw backticks.
        val open = MarkdownParser.parse("```py\nprint(1)\nfor i in")
        assertEquals(MdBlock.Code("py", "print(1)\nfor i in", false), open.single())
    }

    @Test fun listsWithNestingTasksAndLooseItems() {
        val b = MarkdownParser.parse("- one\n- two\n  - nested\n\n- three\n1. first\n2) second\n- [x] done\n- [ ] todo")
        val list = b.single() as MdBlock.ListBlock
        assertEquals(listOf("one", "two", "nested", "three", "first", "second", "done", "todo"), list.items.map { it.text })
        assertEquals(1, list.items[2].depth)
        assertTrue(list.items[4].ordered)
        assertEquals(2, list.items[5].number)
        assertEquals(true, list.items[6].checked)
        assertEquals(false, list.items[7].checked)
    }

    @Test fun tables() {
        val b = MarkdownParser.parse("| Mode | tok/s |\n|:-----|------:|\n| CLI | 16.1 |\n| APK | 12.2 |\n\nDone")
        val t = b[0] as MdBlock.Table
        assertEquals(listOf("Mode", "tok/s"), t.header)
        assertEquals(listOf(listOf("CLI", "16.1"), listOf("APK", "12.2")), t.rows)
        assertEquals(MdBlock.Paragraph("Done"), b[1])
    }

    @Test fun quotes() {
        val b = MarkdownParser.parse("> quoted\n> more\n\nafter")
        assertEquals(MdBlock.Quote("quoted\nmore"), b[0])
    }

    @Test fun unchangedPrefixBlocksStayEqualWhileStreaming() {
        val a = MarkdownParser.parse("Para one.\n\n```c\nint x;\n```\n\nPara thr")
        val b = MarkdownParser.parse("Para one.\n\n```c\nint x;\n```\n\nPara three is longer")
        assertEquals(a[0], b[0])
        assertEquals(a[1], b[1])
        assertFalse(a[2] == b[2])
    }
}

class InlineParserTest {
    private fun plain(list: List<Inline>): String = list.joinToString("") {
        when (it) {
            is Inline.Plain -> it.text
            is Inline.Code -> "<c>${it.text}</c>"
            is Inline.Styled -> "<${it.style.name.first()}>${plain(it.children)}</${it.style.name.first()}>"
            is Inline.Link -> "<a ${it.url}>${plain(it.children)}</a>"
            is Inline.Math -> "<m>${it.tex}</m>"
        }
    }

    @Test fun emphasisCodeAndLinks() {
        assertEquals("a <B>bold</B> and <I>it</I> <c>x*y</c>", plain(InlineParser.parse("a **bold** and *it* `x*y`")))
        assertEquals("see <a https://x.dev/a>docs</a>.", plain(InlineParser.parse("see [docs](https://x.dev/a).")))
        assertEquals("go <a https://example.com/p>https://example.com/p</a>.", plain(InlineParser.parse("go https://example.com/p.")))
        assertEquals("<S>old</S>", plain(InlineParser.parse("~~old~~")))
    }

    @Test fun snakeCaseIsNotItalic() {
        assertEquals("q4_dflash2_reset and max_seq", plain(InlineParser.parse("q4_dflash2_reset and max_seq")))
    }

    @Test fun unclosedMarkersAreLiteralWhenDoneButStyledWhileStreaming() {
        assertEquals("**half", plain(InlineParser.parse("**half")))
        assertEquals("<B>half</B>", plain(InlineParser.parse("**half", streaming = true)))
        assertEquals("<c>code</c>", plain(InlineParser.parse("`code", streaming = true)))
        assertEquals("2 * 3 = 6", plain(InlineParser.parse("2 * 3 = 6")))
    }
}

class StreamProtocolTest {
    @Test fun parsesEveryEventKind() {
        assertEquals(listOf(StreamEvent.Status("loading")), SseParser.parse("data: {\"status\":\"loading\"}"))
        assertEquals(listOf(StreamEvent.Prefill(10, 300)), SseParser.parse("data: {\"status\":\"prefill\",\"done\":10,\"total\":300}"))
        assertEquals(listOf(StreamEvent.Think("hmm")), SseParser.parse("data: {\"think\":\"hmm\"}"))
        assertEquals(listOf(StreamEvent.Text("Hi")), SseParser.parse("data: {\"t\":\"Hi\"}"))
        assertEquals(listOf(StreamEvent.ToolChunk("<function=x>"), StreamEvent.ToolEnd), SseParser.parse("data: {\"tc\":\"<function=x>\",\"tc_end\":true}"))
        val done = SseParser.parse("data: {\"done\":true,\"tokens\":42,\"tok_s\":12.5,\"pos\":900,\"mem_avail_mb\":3000}").single() as StreamEvent.Done
        assertEquals(42, done.tokens); assertEquals(12.5, done.tokS, 1e-9); assertEquals(900, done.pos)
        assertEquals(listOf(StreamEvent.Error("The engine reported an error: boom.")), SseParser.parse("data: {\"error\":\"boom\"}"))
        assertTrue(SseParser.parse(": keepalive").isEmpty())
        assertTrue(SseParser.parse("data: not json").isEmpty())
    }

    @Test fun requestBodyMatchesEngineContract() {
        val j = JSONObject(ChatRequest(sessionId = "s_1", message = "hi \"there\"", system = "sys", think = true, maxThinkingTokens = 1024, reset = true, temp = 0.6f).toJson())
        assertEquals("s_1", j.getString("session_id"))
        assertEquals("hi \"there\"", j.getString("message"))
        assertEquals("sys", j.getString("system"))
        assertTrue(j.getBoolean("think")); assertTrue(j.getBoolean("reset"))
        assertEquals(1024, j.getInt("max_thinking_tokens"))
        assertFalse(j.has("role"))
        val tool = JSONObject(ChatRequest(sessionId = "s_1", message = "r", role = "tool").toJson())
        assertEquals("tool", tool.getString("role"))
        assertFalse(tool.has("max_thinking_tokens"))
    }

    @Test fun promptsRebuildDocumentsExactly() {
        assertEquals("[Attached document: a.md]\nBODY\n\nPlease summarize this document concisely.", Prompts.prompt("", "a.md", "BODY", false))
        assertEquals("[Attached document: a.md]\nBODY\n\nwhat?", Prompts.prompt("what?", "a.md", "BODY", false))
        assertEquals("What do you see in this image?", Prompts.prompt("", null, null, true))
    }
}
