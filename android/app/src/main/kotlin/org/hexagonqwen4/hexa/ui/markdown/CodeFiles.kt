package org.hexagonqwen4.hexa.ui.markdown

import androidx.compose.runtime.staticCompositionLocalOf

/** Provided by the chat screen; when set, code blocks get a Save button. Called with (suggested file name, code). */
val LocalCodeSaver = staticCompositionLocalOf<((String, String) -> Unit)?> { null }

/** Suggests a file name for a code block: a name the model wrote in the first line, else snippet.<ext>. */
object CodeFiles {
    private val ext = mapOf(
        "kotlin" to "kt", "kt" to "kt", "kts" to "kts", "java" to "java", "python" to "py", "py" to "py",
        "javascript" to "js", "js" to "js", "jsx" to "jsx", "typescript" to "ts", "ts" to "ts", "tsx" to "tsx",
        "html" to "html", "htm" to "html", "css" to "css", "scss" to "scss", "json" to "json", "xml" to "xml",
        "svg" to "svg", "yaml" to "yaml", "yml" to "yml", "toml" to "toml", "ini" to "ini", "sql" to "sql",
        "bash" to "sh", "sh" to "sh", "shell" to "sh", "zsh" to "sh", "powershell" to "ps1", "ps1" to "ps1",
        "c" to "c", "h" to "h", "cpp" to "cpp", "c++" to "cpp", "hpp" to "hpp", "cs" to "cs", "csharp" to "cs",
        "go" to "go", "rust" to "rs", "rs" to "rs", "swift" to "swift", "ruby" to "rb", "rb" to "rb",
        "php" to "php", "lua" to "lua", "r" to "r", "dart" to "dart", "scala" to "scala", "markdown" to "md",
        "md" to "md", "dockerfile" to "Dockerfile", "makefile" to "Makefile", "gradle" to "gradle",
        "csv" to "csv", "tex" to "tex", "latex" to "tex", "text" to "txt", "txt" to "txt",
    )
    private val nameInComment = Regex("""^\s*(?://|#|--|/\*|<!--|;)\s*(?:file(?:name)?:\s*)?([\w][\w.\-/]*\.[A-Za-z0-9]{1,6})\s*(?:\*/|-->)?\s*$""")

    fun suggestName(lang: String, code: String): String {
        val first = code.lineSequence().firstOrNull { it.isNotBlank() }.orEmpty()
        nameInComment.find(first)?.groupValues?.get(1)?.substringAfterLast('/')?.let { return it }
        val e = ext[lang.lowercase().trim()] ?: "txt"
        return if (e == "Dockerfile" || e == "Makefile") e else "snippet.$e"
    }
}
