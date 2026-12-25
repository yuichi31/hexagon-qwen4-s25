package org.hexagonqwen4.hexa

import org.hexagonqwen4.hexa.chat.ChatMessage
import org.hexagonqwen4.hexa.chat.ChatText
import org.hexagonqwen4.hexa.chat.ToolStep
import org.hexagonqwen4.hexa.ui.markdown.Inline
import org.hexagonqwen4.hexa.ui.markdown.InlineParser
import org.hexagonqwen4.hexa.ui.markdown.MarkdownParser
import org.hexagonqwen4.hexa.ui.markdown.MdBlock
import org.hexagonqwen4.hexa.ui.markdown.TexText
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TexTextTest {
    private fun u(s: String) = TexText.toUnicode(s)

    @Test fun greekAndOperators() {
        assertEquals("α + β ≤ γ", u("\\alpha + \\beta \\le \\gamma"))
        assertEquals("a × b · c", u("a \\times b \\cdot c"))
        assertEquals("x → ∞", u("x \\to \\infty"))
    }

    @Test fun scripts() {
        assertEquals("x²", u("x^2"))
        assertEquals("e^(iπ)", u("e^{i\\pi}")) // π has no superscript form
        assertEquals("aₙ₊₁", u("a_{n+1}"))
        assertEquals("x⁻¹", u("x^{-1}"))
        // q has no superscript form: falls back to readable caret notation
        assertEquals("x^(q+1)", u("x^{q+1}"))
    }

    @Test fun fractionsAndRoots() {
        assertEquals("¹⁄₂", u("\\frac{1}{2}"))
        assertEquals("(a+b)/c", u("\\frac{a+b}{c}"))
        assertEquals("√2", u("\\sqrt{2}"))
        assertEquals("√(x+1)", u("\\sqrt{x+1}"))
        assertEquals("∛x", u("\\sqrt[3]{x}"))
        assertEquals("C(n, k)", u("\\binom{n}{k}"))
    }

    @Test fun textBlackboardAccentsAndEnvironments() {
        assertEquals("x ∈ ℝ", u("x \\in \\mathbb{R}"))
        assertEquals("v if x > 0", u("v \\text{ if } x > 0"))
        assertEquals("x\u0302", u("\\hat{x}"))
        assertEquals("(x)", u("\\left( x \\right)"))
        assertEquals("a = b\nc = d", u("\\begin{aligned} a &= b \\\\ c &= d \\end{aligned}"))
        assertEquals("E = mc²", u("E = mc^2"))
        assertEquals("∑ᵢ₌₁ⁿ i = n(n+1)/2", u("\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}"))
    }

    @Test fun neverThrowsOnBrokenInput() {
        for (s in listOf("\\frac{", "x^", "\\", "{{{", "\\sqrt[", "a_{", "\\begin{matrix")) u(s)
    }
}

class MathParsingTest {
    @Test fun inlineDollarMath() {
        val spans = InlineParser.parse("Energy is \$E = mc^2\$ here.")
        assertEquals(Inline.Math("E = mc^2"), spans[1])
    }

    @Test fun pricesAreNotMath() {
        assertTrue(InlineParser.parse("It costs \$5 and \$10.").none { it is Inline.Math })
        assertTrue(InlineParser.parse("Between \$5-\$10 a month").none { it is Inline.Math })
        assertTrue(InlineParser.parse("Pay \$ 20 now \$").none { it is Inline.Math })
        assertTrue(InlineParser.parse("Set \$HOME/\$USER first").none { it is Inline.Math })
        assertTrue(InlineParser.parse("Area is \$A = \\pi r^2\$.").any { it is Inline.Math })
        assertTrue(InlineParser.parse("Segment \$AB\$ is 5").any { it is Inline.Math })
    }

    @Test fun parenAndBracketForms() {
        assertEquals(Inline.Math("x^2"), InlineParser.parse("see \\(x^2\\) now")[1])
        assertTrue(InlineParser.parse("arr\\[0\\] is first").none { it is Inline.Math })
    }

    @Test fun escapedDollarStaysLiteral() {
        val spans = InlineParser.parse("\\\$5 flat")
        assertEquals(listOf<Inline>(Inline.Plain("\$5 flat")), spans)
    }

    @Test fun displayMathBlocks() {
        val one = MarkdownParser.parse("Before\n\n\$\$a^2 + b^2 = c^2\$\$\n\nAfter")
        assertEquals(MdBlock.Math("a^2 + b^2 = c^2"), one[1])
        val multi = MarkdownParser.parse("\\[\n\\int_0^1 x\\,dx\n\\]\nDone")
        assertEquals(MdBlock.Math("\\int_0^1 x\\,dx"), multi[0])
        assertEquals(MdBlock.Paragraph("Done"), multi[1])
        val fenced = MarkdownParser.parse("\$\$\nx\n\$\$")
        assertEquals(listOf<MdBlock>(MdBlock.Math("x")), fenced)
    }

    @Test fun unclosedDisplayMathWhileStreamingTakesTheRest() {
        val b = MarkdownParser.parse("\$\$\n\\frac{a}{b")
        assertEquals(1, b.size)
        assertTrue(b[0] is MdBlock.Math)
    }
}

class ChatTextTest {
    @Test fun speechDropsMarkupAndCode() {
        val md = "# Title\n\nHere is **bold** and a [link](https://x.org).\n\n```kotlin\nval x = 1\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- item one\n- item two"
        val sp = ChatText.toSpeech(md)
        assertTrue(sp.startsWith("Title."))
        assertTrue(sp.contains("Here is bold and a link."))
        assertTrue(sp.contains("Code block skipped."))
        assertFalse(sp.contains("val x"))
        assertTrue(sp.contains("There's a table here"))
        assertTrue(sp.contains("item one."))
        assertFalse(sp.contains("https"))
    }

    @Test fun chunksRespectLimitAndSentences() {
        val text = (1..60).joinToString(" ") { "Sentence number $it is here." }
        val parts = ChatText.chunks(text, 200)
        assertTrue(parts.all { it.length <= 200 })
        assertEquals(text.replace(" ", ""), parts.joinToString("").replace(" ", ""))
        assertTrue(parts.first().endsWith("."))
        assertEquals(emptyList<String>(), ChatText.chunks("   ", 100))
    }

    @Test fun searchFindsSnippetAroundMatch() {
        val long = "x".repeat(100) + " the KV cache resumes instantly " + "y".repeat(100)
        val hit = ChatText.findIn("s1", "Notes", listOf("nothing here", long), "kv CACHE")
        assertNotNull(hit)
        hit!!
        assertTrue(hit.snippet.startsWith("…"))
        assertTrue(hit.snippet.endsWith("…"))
        assertEquals("KV cache", hit.snippet.substring(hit.matchStart, hit.matchStart + hit.matchLength))
        assertNull(ChatText.findIn("s1", "Notes", listOf("abc"), "z"))
        assertNull(ChatText.findIn("s1", "Notes", listOf("abc"), "zz"))
    }

    @Test fun markdownExportHasEveryTurn() {
        val msgs = listOf(
            ChatMessage(1, true, "What is 2+2?", docName = "sheet.csv"),
            ChatMessage(2, false, "It's **4**.", think = "simple", tools = listOf(ToolStep("Web search: 2+2", "web_search")), tokS = 10.5),
            ChatMessage(3, true, "Thanks"),
            ChatMessage(4, false, "", stopped = true),
        )
        val md = ChatText.toMarkdown("Math", msgs, exportedAt = 0L)
        assertTrue(md.startsWith("# Math\n"))
        assertTrue(md.contains("**You**"))
        assertTrue(md.contains("> Attached: sheet.csv"))
        assertTrue(md.contains("It's **4**."))
        assertTrue(md.contains("<summary>Thinking</summary>"))
        assertTrue(md.contains("Tools used (1)"))
        assertTrue(md.contains("10.5 tok/s"))
        assertTrue(md.contains("_(stopped before replying)_"))
    }
}

class CodeFilesTest {
    @Test fun usesNameFromFirstLineComment() {
        assertEquals("app.py", org.hexagonqwen4.hexa.ui.markdown.CodeFiles.suggestName("python", "# app.py\nprint(1)"))
        assertEquals("Main.kt", org.hexagonqwen4.hexa.ui.markdown.CodeFiles.suggestName("kotlin", "// src/Main.kt\nfun main() {}"))
        assertEquals("index.html", org.hexagonqwen4.hexa.ui.markdown.CodeFiles.suggestName("html", "<!-- index.html -->\n<p>"))
    }

    @Test fun fallsBackToSnippetWithExtension() {
        assertEquals("snippet.rs", org.hexagonqwen4.hexa.ui.markdown.CodeFiles.suggestName("rust", "fn main() {}"))
        assertEquals("snippet.txt", org.hexagonqwen4.hexa.ui.markdown.CodeFiles.suggestName("", "hello"))
        assertEquals("snippet.py", org.hexagonqwen4.hexa.ui.markdown.CodeFiles.suggestName("py", "# compute the answer\nx = 1"))
        assertEquals("Dockerfile", org.hexagonqwen4.hexa.ui.markdown.CodeFiles.suggestName("dockerfile", "FROM alpine"))
    }
}
