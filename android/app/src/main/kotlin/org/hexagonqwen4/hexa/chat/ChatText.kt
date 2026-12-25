package org.hexagonqwen4.hexa.chat

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Plain-text transforms of chat content: export, speech, search. Pure, so they're unit-tested. */
object ChatText {

    /** A chat as a Markdown document you can keep, share or open on a laptop. */
    fun toMarkdown(title: String, messages: List<ChatMessage>, exportedAt: Long = System.currentTimeMillis()): String = buildString {
        append("# ").append(title.ifBlank { "Chat" }).append("\n\n")
        append("_Exported from Hexa (Qwen4 on-device), ")
            .append(SimpleDateFormat("d MMM yyyy, HH:mm", Locale.US).format(Date(exportedAt))).append("_\n")
        for (m in messages) {
            append("\n---\n\n")
            if (m.isUser) {
                append("**You**")
                if (m.skillId != null) append(" · skill: ").append(m.skillId)
                append("\n\n")
                if (m.docName != null) append("> Attached: ").append(m.docName).append("\n\n")
                if (m.imagePath != null) append("> Attached an image\n\n")
                append(m.text.ifEmpty { "_(attachment only)_" }).append('\n')
            } else {
                append("**Qwen4**\n\n")
                if (m.plan.isNotEmpty()) {
                    m.plan.forEach { s ->
                        append(if (s.state == org.hexagonqwen4.hexa.skills.StepState.Done) "- [x] " else "- [ ] ").append(s.text).append('\n')
                    }
                    append('\n')
                }
                if (m.tools.isNotEmpty()) {
                    append("<details><summary>Tools used (").append(m.tools.size).append(")</summary>\n\n")
                    m.tools.forEach { append("- ").append(it.label).append(if (it.denied) " (denied)" else "").append('\n') }
                    append("\n</details>\n\n")
                }
                if (m.think.isNotEmpty()) {
                    append("<details><summary>Thinking</summary>\n\n").append(m.think.trim()).append("\n\n</details>\n\n")
                }
                when {
                    m.text.isNotEmpty() -> append(m.text.trim()).append('\n')
                    m.stopped -> append("_(stopped before replying)_\n")
                    m.error != null -> append("_(").append(m.error).append(")_\n")
                }
                if (m.tokS > 0.05) append("\n<sub>").append(String.format(Locale.US, "%.1f tok/s", m.tokS)).append("</sub>\n")
            }
        }
    }

    /**
     * What Read aloud says: prose only. Code and tables are announced rather than spelled out, link
     * targets and Markdown punctuation are dropped.
     */
    fun toSpeech(md: String): String {
        val out = StringBuilder()
        var inCode = false
        var tableAnnounced = false
        for (raw in md.replace("\r\n", "\n").lines()) {
            val line = raw.trim()
            if (line.startsWith("```") || line.startsWith("~~~")) {
                if (!inCode) out.append("Code block skipped.\n")
                inCode = !inCode
                continue
            }
            if (inCode) continue
            if (line.startsWith("|")) {
                if (!tableAnnounced) { out.append("There's a table here; see the screen.\n"); tableAnnounced = true }
                continue
            }
            tableAnnounced = false
            if (line.isEmpty() || line.matches(Regex("^[-*_]{3,}$"))) { out.append('\n'); continue }
            var t = line
                .replace(Regex("^#{1,6}\\s+"), "")
                .replace(Regex("^>\\s?"), "")
                .replace(Regex("^(?:[-*+•]|\\d{1,3}[.)])\\s+(?:\\[[ xX>]]\\s+)?"), "")
                .replace(Regex("\\[([^\\]]+)]\\([^)]*\\)"), "$1")
                .replace(Regex("https?://\\S+"), "link")
                .replace(Regex("`([^`]*)`"), "$1")
                .replace(Regex("[*_~]{1,3}"), "")
            t = t.replace(Regex("\\s+"), " ").trim()
            if (t.isNotEmpty()) {
                out.append(t)
                if (!t.last().let { it == '.' || it == '!' || it == '?' || it == ':' }) out.append('.')
                out.append('\n')
            }
        }
        return out.toString().replace(Regex("\n{3,}"), "\n\n").trim()
    }

    /** Splits speech into chunks under the TTS engine's input limit, preferring sentence ends. */
    fun chunks(text: String, max: Int): List<String> {
        if (text.length <= max) return if (text.isBlank()) emptyList() else listOf(text)
        val out = ArrayList<String>()
        var rest = text
        while (rest.length > max) {
            val window = rest.substring(0, max)
            var cut = maxOf(window.lastIndexOf(". "), window.lastIndexOf('\n'), window.lastIndexOf("? "), window.lastIndexOf("! "))
            if (cut < max / 3) cut = window.lastIndexOf(' ')
            if (cut <= 0) cut = max - 1
            out += rest.substring(0, cut + 1).trim()
            rest = rest.substring(cut + 1)
        }
        if (rest.isNotBlank()) out += rest.trim()
        return out
    }

    /** A search hit: which chat, and a short snippet around the first match. */
    data class Hit(val sessionId: String, val title: String, val snippet: String, val matchStart: Int, val matchLength: Int)

    /** Finds [query] (case-insensitive) in a chat's messages; returns a ~90-char snippet around the first hit. */
    fun findIn(sessionId: String, title: String, texts: List<String>, query: String): Hit? {
        val q = query.trim()
        if (q.length < 2) return null
        for (t in texts) {
            val i = t.indexOf(q, ignoreCase = true)
            if (i < 0) continue
            val start = maxOf(0, i - 36)
            val end = minOf(t.length, i + q.length + 54)
            val prefix = if (start > 0) "…" else ""
            val suffix = if (end < t.length) "…" else ""
            val body = t.substring(start, end).replace('\n', ' ')
            return Hit(sessionId, title, prefix + body + suffix, prefix.length + (i - start), q.length)
        }
        return null
    }
}
