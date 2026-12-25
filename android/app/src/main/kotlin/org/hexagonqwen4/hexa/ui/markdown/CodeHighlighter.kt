package org.hexagonqwen4.hexa.ui.markdown

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.withStyle
import org.hexagonqwen4.hexa.ui.theme.HexaColors

/** Single-pass lexical highlighter: comments, strings, numbers, keywords. Good enough, never slow. */
object CodeHighlighter {
    private val keywords = setOf(
        // C family / Java / Kotlin / JS / TS / Rust / Go / Swift
        "if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue", "return",
        "class", "struct", "enum", "interface", "object", "fun", "fn", "func", "function", "def", "lambda",
        "val", "var", "let", "const", "static", "final", "public", "private", "protected", "internal",
        "import", "from", "package", "export", "module", "use", "using", "namespace", "include",
        "new", "delete", "this", "self", "super", "try", "catch", "finally", "throw", "throws", "raise",
        "except", "with", "as", "in", "is", "not", "and", "or", "null", "nil", "None", "true", "false",
        "True", "False", "void", "int", "long", "float", "double", "char", "bool", "boolean", "string",
        "async", "await", "yield", "match", "when", "impl", "trait", "pub", "mut", "where", "type",
        "typedef", "extends", "implements", "override", "suspend", "data", "sealed", "inline", "unsafe",
        "pass", "elif", "global", "nonlocal", "assert", "goto", "volatile", "register", "extern", "sizeof",
        // shell / SQL
        "then", "fi", "done", "esac", "echo", "export", "local", "select", "insert", "update",
        "into", "values", "create", "table", "join", "left", "right", "inner", "on", "group", "by", "order",
        "SELECT", "FROM", "WHERE", "INSERT", "UPDATE", "DELETE", "CREATE", "TABLE", "JOIN", "ON", "GROUP",
        "BY", "ORDER", "AND", "OR", "NOT", "NULL", "AS", "INTO", "VALUES", "LIMIT",
    )

    private val hashComment = setOf("python", "py", "bash", "sh", "shell", "zsh", "yaml", "yml", "toml", "ruby", "rb", "r", "perl", "make", "makefile", "dockerfile", "conf", "ini", "powershell", "ps1")
    private val dashComment = setOf("sql", "lua", "haskell", "hs")
    /** Markup and prose: no keyword colouring (words like "in" are content there), only strings and comments. */
    private val markup = setOf("html", "htm", "xml", "svg", "markdown", "md", "text", "txt", "plain")

    fun highlight(code: String, lang: String, c: HexaColors): AnnotatedString {
        val l = lang.lowercase()
        val kw = SpanStyle(color = if (c.isDark) Color(0xFFC5A3F5) else Color(0xFF7A3FC4))
        val str = SpanStyle(color = if (c.isDark) Color(0xFF9AD19A) else Color(0xFF2F7D32))
        val num = SpanStyle(color = if (c.isDark) Color(0xFFF0B878) else Color(0xFFA0560C))
        val com = SpanStyle(color = c.inkFaint, fontStyle = FontStyle.Italic)
        val isMarkup = l in markup
        val slashes = l !in hashComment && l !in dashComment && !isMarkup
        val hash = l in hashComment || l.isEmpty()
        val dash = l in dashComment
        if (code.length > 60_000) return AnnotatedString(code)
        return buildAnnotatedString {
            var i = 0
            val n = code.length
            while (i < n) {
                val ch = code[i]
                // comments
                if (slashes && ch == '/' && i + 1 < n && code[i + 1] == '/' ||
                    hash && ch == '#' && (l.isNotEmpty() || i == 0 || code[i - 1] == '\n' || code[i - 1] == ' ') ||
                    dash && ch == '-' && i + 1 < n && code[i + 1] == '-'
                ) {
                    val end = code.indexOf('\n', i).let { if (it < 0) n else it }
                    withStyle(com) { append(code, i, end) }
                    i = end
                    continue
                }
                if (isMarkup && code.startsWith("<!--", i)) {
                    val end = code.indexOf("-->", i + 4).let { if (it < 0) n else it + 3 }
                    withStyle(com) { append(code, i, end) }
                    i = end
                    continue
                }
                if (slashes && ch == '/' && i + 1 < n && code[i + 1] == '*') {
                    val end = code.indexOf("*/", i + 2).let { if (it < 0) n else it + 2 }
                    withStyle(com) { append(code, i, end) }
                    i = end
                    continue
                }
                // strings
                if (ch == '"' || (!isMarkup && (ch == '\'' || ch == '`'))) {
                    var j = i + 1
                    while (j < n && code[j] != ch && code[j] != '\n') { if (code[j] == '\\') j++; j++ }
                    val end = minOf(n, j + 1)
                    withStyle(str) { append(code, i, end) }
                    i = end
                    continue
                }
                // numbers
                if (ch.isDigit() && (i == 0 || !code[i - 1].isLetterOrDigit() && code[i - 1] != '_')) {
                    var j = i
                    while (j < n && (code[j].isLetterOrDigit() || code[j] == '.' || code[j] == '_')) j++
                    withStyle(num) { append(code, i, j) }
                    i = j
                    continue
                }
                // words
                if (ch.isLetter() || ch == '_') {
                    var j = i
                    while (j < n && (code[j].isLetterOrDigit() || code[j] == '_')) j++
                    val w = code.substring(i, j)
                    if (!isMarkup && w in keywords) withStyle(kw) { append(w) } else append(w)
                    i = j
                    continue
                }
                append(ch)
                i++
            }
        }
    }
}
