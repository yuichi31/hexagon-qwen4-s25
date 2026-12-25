package org.hexagonqwen4.hexa.ui.markdown

import androidx.compose.runtime.Immutable

/**
 * A small, streaming-friendly Markdown block parser. It is deliberately forgiving: an unfinished
 * code fence or list while tokens are still arriving renders as that block, never as raw syntax.
 * Blocks are immutable data, so when a reply grows only the last block's composable changes.
 */
@Immutable
sealed interface MdBlock {
    data class Heading(val level: Int, val text: String) : MdBlock
    data class Paragraph(val text: String) : MdBlock
    data class Code(val lang: String, val code: String, val closed: Boolean) : MdBlock
    data class Quote(val text: String) : MdBlock
    data class ListBlock(val items: List<ListItem>) : MdBlock
    data class Table(val header: List<String>, val align: List<Align>, val rows: List<List<String>>) : MdBlock
    data object Rule : MdBlock
    /** Display math ($$ … $$ or \[ … \]); [tex] is the raw source. */
    data class Math(val tex: String) : MdBlock
}

@Immutable
data class ListItem(val ordered: Boolean, val number: Int, val depth: Int, val text: String, val checked: Boolean?)

enum class Align { Start, Center, End }

object MarkdownParser {
    private val fenceRe = Regex("^ {0,3}(`{3,}|~{3,})\\s*([^`\\s]*)[^`]*$")
    private val headingRe = Regex("^ {0,3}(#{1,6})\\s+(.*?)\\s*#*\\s*$")
    private val ruleRe = Regex("^ {0,3}([-*_])(\\s*\\1){2,}\\s*$")
    private val quoteRe = Regex("^ {0,3}>\\s?(.*)$")
    private val itemRe = Regex("^(\\s*)([-*+]|\\d{1,9}[.)])\\s+(.*)$")
    private val taskRe = Regex("^\\[([ xX])]\\s+(.*)$")
    private val tableSepRe = Regex("^\\s*\\|?\\s*:?-{1,}:?\\s*(\\|\\s*:?-{1,}:?\\s*)*\\|?\\s*$")

    fun parse(src: String): List<MdBlock> {
        val lines = src.replace("\r\n", "\n").split('\n')
        val out = ArrayList<MdBlock>()
        val para = StringBuilder()
        fun flushPara() {
            if (para.isNotEmpty()) {
                out += MdBlock.Paragraph(para.toString().trimEnd())
                para.setLength(0)
            }
        }
        var i = 0
        while (i < lines.size) {
            val line = lines[i]

            val fence = fenceRe.matchEntire(line)
            if (fence != null) {
                flushPara()
                val marker = fence.groupValues[1]
                val lang = fence.groupValues[2]
                val code = StringBuilder()
                var j = i + 1
                var closed = false
                while (j < lines.size) {
                    val t = lines[j].trim()
                    if (t.length >= marker.length && t.all { it == marker[0] }) { closed = true; break }
                    if (j > i + 1) code.append('\n')
                    code.append(lines[j])
                    j++
                }
                out += MdBlock.Code(lang, code.toString(), closed)
                i = if (closed) j + 1 else j
                continue
            }

            if (line.isBlank()) { flushPara(); i++; continue }

            val trimmed = line.trim()
            if (trimmed.startsWith("$$") || trimmed.startsWith("\\[")) {
                val close = if (trimmed.startsWith("$$")) "$$" else "\\]"
                val rest = trimmed.substring(2)
                if (rest.trimEnd().endsWith(close)) {
                    // One-line display math: $$ x $$ (an empty "$$ $$" is just dropped).
                    val body = rest.trimEnd().removeSuffix(close)
                    flushPara()
                    if (body.isNotBlank()) out += MdBlock.Math(body.trim())
                    i++
                    continue
                }
                flushPara()
                val tex = StringBuilder(rest)
                var j = i + 1
                while (j < lines.size) {
                    val t = lines[j].trimEnd()
                    if (t.endsWith(close)) { tex.append('\n').append(t.removeSuffix(close)); j++; break }
                    tex.append('\n').append(lines[j])
                    j++
                }
                out += MdBlock.Math(tex.toString().trim())
                i = j
                continue
            }

            val heading = headingRe.matchEntire(line)
            if (heading != null) {
                flushPara()
                out += MdBlock.Heading(heading.groupValues[1].length, heading.groupValues[2])
                i++
                continue
            }

            if (ruleRe.matches(line)) { flushPara(); out += MdBlock.Rule; i++; continue }

            if (quoteRe.matches(line)) {
                flushPara()
                val q = StringBuilder()
                while (i < lines.size) {
                    val m = quoteRe.matchEntire(lines[i]) ?: break
                    if (q.isNotEmpty()) q.append('\n')
                    q.append(m.groupValues[1])
                    i++
                }
                out += MdBlock.Quote(q.toString())
                continue
            }

            if (para.isEmpty() && itemRe.matches(line)) {
                val items = ArrayList<ListItem>()
                val indents = ArrayList<Int>()
                while (i < lines.size) {
                    val l = lines[i]
                    val m = itemRe.matchEntire(l)
                    if (m != null) {
                        val indent = m.groupValues[1].replace("\t", "    ").length
                        while (indents.isNotEmpty() && indents.last() > indent) indents.removeAt(indents.lastIndex)
                        if (indents.isEmpty() || indents.last() < indent) indents.add(indent)
                        val depth = (indents.size - 1).coerceIn(0, 4)
                        val marker = m.groupValues[2]
                        val ordered = marker.first().isDigit()
                        var body = m.groupValues[3]
                        var checked: Boolean? = null
                        taskRe.matchEntire(body)?.let { t -> checked = t.groupValues[1] != " "; body = t.groupValues[2] }
                        val num = if (ordered) marker.dropLast(1).toIntOrNull() ?: 1 else 0
                        items += ListItem(ordered, num, depth, body, checked)
                        i++
                        continue
                    }
                    if (l.isBlank()) {
                        // A blank line keeps the list going only if another item follows.
                        var k = i + 1
                        while (k < lines.size && lines[k].isBlank()) k++
                        if (k < lines.size && itemRe.matches(lines[k])) { i = k; continue }
                        break
                    }
                    if ((l.startsWith("  ") || l.startsWith("\t")) && items.isNotEmpty()) {
                        val last = items.removeAt(items.lastIndex)
                        items += last.copy(text = last.text + "\n" + l.trim())
                        i++
                        continue
                    }
                    break
                }
                out += MdBlock.ListBlock(items)
                continue
            }

            if (line.contains('|') && i + 1 < lines.size && tableSepRe.matches(lines[i + 1]) && lines[i + 1].contains('-')) {
                flushPara()
                val header = splitRow(line)
                val align = splitRow(lines[i + 1]).map { c ->
                    val t = c.trim()
                    when {
                        t.startsWith(":") && t.endsWith(":") -> Align.Center
                        t.endsWith(":") -> Align.End
                        else -> Align.Start
                    }
                }
                val rows = ArrayList<List<String>>()
                i += 2
                while (i < lines.size && lines[i].contains('|') && lines[i].isNotBlank()) {
                    rows += splitRow(lines[i])
                    i++
                }
                val cols = header.size
                out += MdBlock.Table(
                    header,
                    List(cols) { align.getOrElse(it) { Align.Start } },
                    rows.map { r -> List(cols) { r.getOrElse(it) { "" } } },
                )
                continue
            }

            if (para.isNotEmpty()) para.append('\n')
            para.append(line)
            i++
        }
        flushPara()
        return out
    }

    private fun splitRow(line: String): List<String> {
        var s = line.trim()
        if (s.startsWith("|")) s = s.substring(1)
        if (s.endsWith("|") && !s.endsWith("\\|")) s = s.dropLast(1)
        val cells = ArrayList<String>()
        val cur = StringBuilder()
        var k = 0
        while (k < s.length) {
            val c = s[k]
            if (c == '\\' && k + 1 < s.length && s[k + 1] == '|') { cur.append('|'); k += 2; continue }
            if (c == '|') { cells += cur.toString().trim(); cur.setLength(0) } else cur.append(c)
            k++
        }
        cells += cur.toString().trim()
        return cells
    }
}

/** Inline spans, independent of Compose so they can be unit tested. */
sealed interface Inline {
    data class Plain(val text: String) : Inline
    data class Code(val text: String) : Inline
    data class Styled(val style: Style, val children: List<Inline>) : Inline
    data class Link(val url: String, val children: List<Inline>) : Inline
    /** Inline math ($…$ or \(…\)); [tex] is the raw source. */
    data class Math(val tex: String) : Inline
    enum class Style { Bold, Italic, Strike }
}

object InlineParser {
    private val urlRe = Regex("^https?://[^\\s<>()\\[\\]]*[^\\s<>()\\[\\].,;:!?'\"]")

    /** [streaming] = true treats an unclosed `**`/`` ` `` at the very end as open (styled), not literal. */
    fun parse(s: String, streaming: Boolean = false): List<Inline> = parseRange(s, 0, s.length, streaming)

    private fun parseRange(s: String, from: Int, to: Int, streaming: Boolean): List<Inline> {
        val out = ArrayList<Inline>()
        val plain = StringBuilder()
        fun flush() { if (plain.isNotEmpty()) { out += Inline.Plain(plain.toString()); plain.setLength(0) } }
        var i = from
        while (i < to) {
            val c = s[i]
            when {
                c == '\\' && i + 1 < to && (s[i + 1] == '(' || s[i + 1] == '[') && mathEnd(s, i, to) != null -> {
                    val end = mathEnd(s, i, to)!!
                    flush(); out += Inline.Math(s.substring(i + 2, end)); i = end + 2
                }
                c == '$' && inlineDollarEnd(s, i, to) != null -> {
                    val end = inlineDollarEnd(s, i, to)!!
                    flush(); out += Inline.Math(s.substring(i + 1, end)); i = end + 1
                }
                c == '\\' && i + 1 < to && s[i + 1] in "\\`*_{}[]()#+-.!|~<>$" -> { plain.append(s[i + 1]); i += 2 }
                c == '`' -> {
                    var run = 0
                    while (i + run < to && s[i + run] == '`') run++
                    val fence = "`".repeat(run)
                    val close = s.indexOf(fence, i + run).takeIf { it in 0 until to }
                    if (close != null) {
                        flush(); out += Inline.Code(s.substring(i + run, close).trim().ifEmpty { s.substring(i + run, close) }); i = close + run
                    } else if (streaming && to == s.length) {
                        flush(); out += Inline.Code(s.substring(i + run, to)); i = to
                    } else { plain.append(fence); i += run }
                }
                (c == '*' || c == '_') && i + 1 < to && s[i + 1] == c -> {
                    val delim = "$c$c"
                    val close = findClose(s, i + 2, to, delim)
                    if (close != null && close > i + 2) {
                        flush(); out += Inline.Styled(Inline.Style.Bold, parseRange(s, i + 2, close, streaming)); i = close + 2
                    } else if (close == null && streaming && to == s.length && i + 2 < to) {
                        flush(); out += Inline.Styled(Inline.Style.Bold, parseRange(s, i + 2, to, true)); i = to
                    } else { plain.append(delim); i += 2 }
                }
                c == '~' && i + 1 < to && s[i + 1] == '~' -> {
                    val close = findClose(s, i + 2, to, "~~")
                    if (close != null && close > i + 2) {
                        flush(); out += Inline.Styled(Inline.Style.Strike, parseRange(s, i + 2, close, streaming)); i = close + 2
                    } else { plain.append("~~"); i += 2 }
                }
                (c == '*' || c == '_') && canOpenEmphasis(s, i, to, c) -> {
                    val close = findCloseSingle(s, i + 1, to, c)
                    if (close != null) {
                        flush(); out += Inline.Styled(Inline.Style.Italic, parseRange(s, i + 1, close, streaming)); i = close + 1
                    } else { plain.append(c); i++ }
                }
                c == '[' -> {
                    val endText = findBracket(s, i, to)
                    if (endText != null && endText + 1 < to && s[endText + 1] == '(') {
                        val endUrl = s.indexOf(')', endText + 2).takeIf { it in 0 until to }
                        if (endUrl != null) {
                            val url = s.substring(endText + 2, endUrl).trim().substringBefore(' ')
                            flush(); out += Inline.Link(url, parseRange(s, i + 1, endText, streaming)); i = endUrl + 1
                        } else { plain.append(c); i++ }
                    } else { plain.append(c); i++ }
                }
                c == '<' && s.startsWith("http", i + 1) -> {
                    val end = s.indexOf('>', i).takeIf { it in 0 until to }
                    if (end != null) { flush(); val u = s.substring(i + 1, end); out += Inline.Link(u, listOf(Inline.Plain(u))); i = end + 1 }
                    else { plain.append(c); i++ }
                }
                c == 'h' && (i == from || !s[i - 1].isLetterOrDigit()) && (s.startsWith("http://", i) || s.startsWith("https://", i)) -> {
                    val m = urlRe.find(s.substring(i, to))
                    if (m != null) { flush(); out += Inline.Link(m.value, listOf(Inline.Plain(m.value))); i += m.value.length }
                    else { plain.append(c); i++ }
                }
                else -> { plain.append(c); i++ }
            }
        }
        flush()
        return out
    }

    private val envVarRe = Regex("[A-Z_][A-Z0-9_]*[/:]")

    /** Index of the closing \) or \] for a \( or \[ at [i]. */
    private fun mathEnd(s: String, i: Int, to: Int): Int? {
        val square = s[i + 1] == '['
        val e = s.indexOf(if (square) "\\]" else "\\)", i + 2)
        if (e < i + 3 || e + 2 > to) return null
        // "\[0\]" in prose is usually an escaped bracket, not math: require something math-like.
        if (square && s.substring(i + 2, e).none { it in "\\^_=+" }) return null
        return e
    }

    /**
     * Pandoc's rule for $…$, so prices stay prices: the opening $ is followed by a non-space, the
     * closing one follows a non-space and isn't followed by a digit, and both sit in one paragraph.
     * "$5 and $10" and "$5-$10" are not math; "$x^2$" is.
     */
    private fun inlineDollarEnd(s: String, i: Int, to: Int): Int? {
        if (i + 1 >= to || s[i + 1] == '$' || s[i + 1].isWhitespace()) return null
        if (i > 0 && s[i - 1] == '$') return null
        var k = i + 1
        while (k < to && k - i <= 400) {
            val ch = s[k]
            if (ch == '\\') { k += 2; continue }
            if (ch == '\n' && k + 1 < to && s[k + 1] == '\n') return null
            if (ch == '$') {
                if (s[k - 1].isWhitespace()) return null
                if (k + 1 < to && s[k + 1].isDigit()) return null
                if (k + 1 < to && s[k + 1] == '$') return null
                // $HOME/$USER in prose is shell, not math.
                if (envVarRe.matches(s.substring(i + 1, k))) return null
                return k
            }
            k++
        }
        return null
    }

    private fun canOpenEmphasis(s: String, i: Int, to: Int, c: Char): Boolean {
        if (i + 1 >= to || s[i + 1].isWhitespace()) return false
        // Intraword underscores (snake_case) are never emphasis.
        if (c == '_' && i > 0 && s[i - 1].isLetterOrDigit()) return false
        return true
    }

    private fun findClose(s: String, from: Int, to: Int, delim: String): Int? {
        var k = from
        while (k <= to - delim.length) {
            if (s[k] == '`') { val e = s.indexOf('`', k + 1); if (e in 0 until to) { k = e + 1; continue } }
            if (s.startsWith(delim, k) && k > from && !s[k - 1].isWhitespace()) return k
            k++
        }
        return null
    }

    private fun findCloseSingle(s: String, from: Int, to: Int, c: Char): Int? {
        var k = from
        while (k < to) {
            val ch = s[k]
            if (ch == '`') { val e = s.indexOf('`', k + 1); if (e in 0 until to) { k = e + 1; continue } }
            if (ch == c) {
                val doubled = (k + 1 < to && s[k + 1] == c)
                if (doubled) { k += 2; continue }
                val prevOk = k > from && !s[k - 1].isWhitespace()
                val nextOk = c != '_' || k + 1 >= to || !s[k + 1].isLetterOrDigit()
                if (prevOk && nextOk) return k
            }
            if (ch == '\n' && k + 1 < to && s[k + 1] == '\n') return null
            k++
        }
        return null
    }

    private fun findBracket(s: String, open: Int, to: Int): Int? {
        var depth = 0
        var k = open
        while (k < to) {
            when (s[k]) {
                '[' -> depth++
                ']' -> { depth--; if (depth == 0) return k }
                '\n' -> if (k + 1 < to && s[k + 1] == '\n') return null
            }
            k++
        }
        return null
    }
}
