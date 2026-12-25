package org.hexagonqwen4.hexa.ui.markdown

/**
 * Turns the LaTeX that models write ($x^2$, \frac{a}{b}, \alpha) into readable Unicode text.
 * Not a typesetter: it covers what shows up in chat answers (Greek, operators, scripts, fractions,
 * roots, accents, \text, \mathbb, aligned lines) and leaves anything else readable rather than raw.
 */
object TexText {

    fun toUnicode(tex: String): String {
        val out = Parser(tex).parseAll()
        return out.replace(Regex("[ \\t]{2,}"), " ")
            .replace(Regex("([(\\[{⟨]) "), "$1").replace(Regex(" ([)\\]}⟩])"), "$1")
            .lines().joinToString("\n") { it.trim() }.trim()
    }

    private val symbols: Map<String, String> = mapOf(
        // Greek
        "alpha" to "α", "beta" to "β", "gamma" to "γ", "delta" to "δ", "epsilon" to "ϵ", "varepsilon" to "ε",
        "zeta" to "ζ", "eta" to "η", "theta" to "θ", "vartheta" to "ϑ", "iota" to "ι", "kappa" to "κ",
        "lambda" to "λ", "mu" to "μ", "nu" to "ν", "xi" to "ξ", "pi" to "π", "varpi" to "ϖ", "rho" to "ρ",
        "varrho" to "ϱ", "sigma" to "σ", "varsigma" to "ς", "tau" to "τ", "upsilon" to "υ", "phi" to "ϕ",
        "varphi" to "φ", "chi" to "χ", "psi" to "ψ", "omega" to "ω",
        "Gamma" to "Γ", "Delta" to "Δ", "Theta" to "Θ", "Lambda" to "Λ", "Xi" to "Ξ", "Pi" to "Π",
        "Sigma" to "Σ", "Upsilon" to "Υ", "Phi" to "Φ", "Psi" to "Ψ", "Omega" to "Ω",
        // Operators and relations
        "times" to "×", "cdot" to "·", "div" to "÷", "pm" to "±", "mp" to "∓", "ast" to "∗", "star" to "⋆",
        "circ" to "∘", "bullet" to "•", "oplus" to "⊕", "otimes" to "⊗",
        "le" to "≤", "leq" to "≤", "ge" to "≥", "geq" to "≥", "ne" to "≠", "neq" to "≠", "ll" to "≪", "gg" to "≫",
        "approx" to "≈", "equiv" to "≡", "sim" to "∼", "simeq" to "≃", "cong" to "≅", "propto" to "∝",
        "in" to "∈", "notin" to "∉", "ni" to "∋", "subset" to "⊂", "subseteq" to "⊆", "supset" to "⊃",
        "supseteq" to "⊇", "cup" to "∪", "cap" to "∩", "setminus" to "∖", "emptyset" to "∅", "varnothing" to "∅",
        "forall" to "∀", "exists" to "∃", "nexists" to "∄", "neg" to "¬", "lnot" to "¬", "land" to "∧", "wedge" to "∧",
        "lor" to "∨", "vee" to "∨", "perp" to "⊥", "parallel" to "∥", "mid" to "∣", "angle" to "∠",
        "to" to "→", "rightarrow" to "→", "leftarrow" to "←", "gets" to "←", "leftrightarrow" to "↔",
        "Rightarrow" to "⇒", "implies" to "⇒", "Leftarrow" to "⇐", "Leftrightarrow" to "⇔", "iff" to "⇔",
        "mapsto" to "↦", "uparrow" to "↑", "downarrow" to "↓", "longrightarrow" to "⟶", "longmapsto" to "⟼",
        // Big operators and misc
        "sum" to "∑", "prod" to "∏", "coprod" to "∐", "int" to "∫", "iint" to "∬", "iiint" to "∭", "oint" to "∮",
        "infty" to "∞", "partial" to "∂", "nabla" to "∇", "hbar" to "ℏ", "ell" to "ℓ", "Re" to "ℜ", "Im" to "ℑ",
        "aleph" to "ℵ", "prime" to "′", "degree" to "°", "dagger" to "†", "checkmark" to "✓",
        "ldots" to "…", "dots" to "…", "cdots" to "⋯", "vdots" to "⋮", "ddots" to "⋱",
        "langle" to "⟨", "rangle" to "⟩", "lfloor" to "⌊", "rfloor" to "⌋", "lceil" to "⌈", "rceil" to "⌉",
        "lvert" to "|", "rvert" to "|", "vert" to "|", "Vert" to "‖", "lVert" to "‖", "rVert" to "‖",
        "{" to "{", "}" to "}", "%" to "%", "$" to "$", "&" to "&", "#" to "#", "_" to "_", "|" to "‖",
        // Spacing
        "quad" to "  ", "qquad" to "    ", "," to " ", ";" to " ", ":" to " ", "!" to "", " " to " ",
        // Named functions keep their names
        "sin" to "sin", "cos" to "cos", "tan" to "tan", "cot" to "cot", "sec" to "sec", "csc" to "csc",
        "arcsin" to "arcsin", "arccos" to "arccos", "arctan" to "arctan", "sinh" to "sinh", "cosh" to "cosh",
        "tanh" to "tanh", "log" to "log", "ln" to "ln", "lg" to "lg", "exp" to "exp", "lim" to "lim",
        "max" to "max", "min" to "min", "sup" to "sup", "inf" to "inf", "det" to "det", "dim" to "dim",
        "ker" to "ker", "gcd" to "gcd", "arg" to "arg", "deg" to "deg", "Pr" to "Pr", "mod" to "mod",
        "bmod" to "mod", "argmax" to "argmax", "argmin" to "argmin",
    )

    /** Commands that only size or space things; dropped. */
    private val dropped = setOf(
        "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr",
        "displaystyle", "textstyle", "scriptstyle", "limits", "nolimits", "middle", "nonumber", "notag", "label",
    )

    /** Commands whose single argument is plain text. */
    private val textLike = setOf("text", "textrm", "textnormal", "mbox", "textit", "textbf", "texttt", "textsf")
    /** Commands whose single argument is math with a font change we can't show; keep the content. */
    private val fontLike = setOf(
        "mathrm", "mathbf", "mathit", "mathsf", "mathtt", "boldsymbol", "bm", "mathcal", "mathscr",
        "mathfrak", "operatorname", "underline", "emph", "pmb",
    )

    private val combining = mapOf(
        "hat" to '\u0302', "widehat" to '\u0302', "bar" to '\u0304', "overline" to '\u0305', "vec" to '\u20D7',
        "dot" to '\u0307', "ddot" to '\u0308', "tilde" to '\u0303', "widetilde" to '\u0303', "check" to '\u030C',
        "acute" to '\u0301', "grave" to '\u0300', "breve" to '\u0306',
    )

    private val blackboard = mapOf(
        'R' to "ℝ", 'N' to "ℕ", 'Z' to "ℤ", 'Q' to "ℚ", 'C' to "ℂ", 'P' to "ℙ", 'H' to "ℍ",
        'E' to "𝔼", 'F' to "𝔽", 'K' to "𝕂", '1' to "𝟙",
    )

    private const val SUP_FROM = "0123456789+-=()abcdefghijklmnoprstuvwxyzABDEGHIJKLMNOPRTUVWnθi"
    private const val SUP_TO = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻᴬᴮᴰᴱᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾᴿᵀᵁⱽᵂⁿᶿⁱ"
    private const val SUB_FROM = "0123456789+-=()aehijklmnoprstuvxβγρφχ"
    private const val SUB_TO = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵧᵨᵩᵪ"

    private fun mapScript(s: String, from: String, to: String): String? {
        val sb = StringBuilder()
        for (ch in s) {
            when {
                ch == ' ' -> {}
                ch == '−' -> { val k = from.indexOf('-'); sb.append(to[k]) }
                ch == '′' -> sb.append('′')
                ch == '∗' || ch == '*' -> if (from === SUP_FROM) sb.append('*') else return null
                else -> { val k = from.indexOf(ch); if (k < 0) return null; sb.append(to[k]) }
            }
        }
        return sb.toString()
    }

    fun superscript(s: String): String? = mapScript(s, SUP_FROM, SUP_TO)
    fun subscript(s: String): String? = mapScript(s, SUB_FROM, SUB_TO)

    /** Parenthesise anything longer than one simple token, so a/b stays unambiguous. */
    private fun atom(s: String): String {
        val t = s.trim()
        if (t.isEmpty()) return t
        if (t.matches(Regex("[\\p{L}\\p{N}.′]+")) || t.length == 1) return t
        // f(x), n(n+1): a name applied to one bracket group reads fine without more brackets.
        if (t.matches(Regex("[\\p{L}\\p{N}.′]+\\([^()]*\\)"))) return t
        if (t.startsWith("(") && t.endsWith(")") && balanced(t.substring(1, t.length - 1))) return t
        return "($t)"
    }

    private fun balanced(s: String): Boolean {
        var d = 0
        for (ch in s) { if (ch == '(') d++ else if (ch == ')') { d--; if (d < 0) return false } }
        return d == 0
    }

    private class Parser(val s: String) {
        var i = 0

        fun parseAll(): String = parseUntil(null)

        /** Reads until [close] (a closing brace) or the end. */
        fun parseUntil(close: Char?): String {
            val out = StringBuilder()
            while (i < s.length) {
                val ch = s[i]
                when {
                    close != null && ch == close -> { i++; return out.toString() }
                    ch == '\\' -> out.append(command())
                    ch == '{' -> { i++; out.append(parseUntil('}')) }
                    ch == '^' || ch == '_' -> {
                        i++
                        val arg = argument()
                        val mapped = if (ch == '^') superscript(arg) else subscript(arg)
                        out.append(
                            when {
                                mapped != null && arg.isNotEmpty() -> mapped
                                arg.length <= 1 -> "$ch$arg"
                                else -> "$ch(" + arg + ")"
                            }
                        )
                    }
                    ch == '&' -> i++
                    ch == '~' -> { out.append(' '); i++ }
                    ch == '\n' -> { out.append(' '); i++ }
                    ch == '-' -> { out.append('−'); i++ }
                    ch == '\'' -> { out.append('′'); i++ }
                    else -> { out.append(ch); i++ }
                }
            }
            return out.toString()
        }

        /** One argument: a {group}, a \command, or a single character. */
        fun argument(): String {
            while (i < s.length && s[i] == ' ') i++
            if (i >= s.length) return ""
            return when (s[i]) {
                '{' -> { i++; parseUntil('}') }
                '\\' -> command()
                else -> s[i++].toString().let { if (it == "-") "−" else it }
            }
        }

        /** Raw text of a {group}, for \text{...}. */
        fun rawGroup(): String {
            while (i < s.length && s[i] == ' ') i++
            if (i >= s.length || s[i] != '{') return if (i < s.length) s[i++].toString() else ""
            var depth = 0
            val start = i + 1
            while (i < s.length) {
                when (s[i]) {
                    '{' -> depth++
                    '}' -> { depth--; if (depth == 0) { i++; return s.substring(start, i - 1) } }
                    '\\' -> i++
                }
                i++
            }
            return s.substring(start)
        }

        fun optional(): String? {
            while (i < s.length && s[i] == ' ') i++
            if (i >= s.length || s[i] != '[') return null
            val end = s.indexOf(']', i)
            if (end < 0) return null
            val inner = s.substring(i + 1, end)
            i = end + 1
            return toUnicode(inner)
        }

        fun command(): String {
            i++ // the backslash
            if (i >= s.length) return ""
            val c0 = s[i]
            if (c0 == '\\') { i++; return "\n" }
            if (!c0.isLetter()) {
                i++
                return symbols[c0.toString()] ?: c0.toString()
            }
            val st = i
            while (i < s.length && s[i].isLetter()) i++
            val name = s.substring(st, i)
            return when {
                name in dropped -> {
                    if (name == "label") rawGroup()
                    // \left( keeps its bracket; \left. is an invisible one.
                    if (name == "left" || name == "right" || name.startsWith("big") || name.startsWith("Big")) {
                        if (i < s.length && s[i] == '.') { i++; "" } else ""
                    } else ""
                }
                name == "begin" || name == "end" -> { rawGroup(); "" }
                name in textLike -> rawGroup()
                name in fontLike -> argument()
                name == "mathbb" || name == "Bbb" -> {
                    val a = rawGroup()
                    a.map { blackboard[it] ?: it.toString() }.joinToString("")
                }
                name == "frac" || name == "dfrac" || name == "tfrac" || name == "cfrac" -> {
                    val a = argument().trim()
                    val b = argument().trim()
                    val sup = superscript(a)
                    val sub = subscript(b)
                    if (a.all { it.isDigit() } && b.all { it.isDigit() } && a.isNotEmpty() && b.isNotEmpty() && sup != null && sub != null) {
                        "$sup⁄$sub"
                    } else "${atom(a)}/${atom(b)}"
                }
                name == "binom" || name == "dbinom" || name == "tbinom" -> {
                    val a = argument().trim(); val b = argument().trim()
                    "C($a, $b)"
                }
                name == "sqrt" -> {
                    val n = optional()
                    val a = argument().trim()
                    val root = when (n) { null -> "√"; "3" -> "∛"; "4" -> "∜"; else -> (superscript(n) ?: n) + "√" }
                    root + atom(a)
                }
                name in combining -> {
                    val a = argument()
                    val mark = combining.getValue(name)
                    if (a.length == 1) "$a$mark" else a.map { "$it$mark" }.joinToString("")
                }
                name == "not" -> {
                    val a = argument()
                    when (a) { "=" -> "≠"; "∈" -> "∉"; "⊂" -> "⊄"; else -> a + "\u0338" }
                }
                name == "overset" || name == "stackrel" -> { argument(); argument() }
                name == "underbrace" || name == "overbrace" || name == "boxed" || name == "phantom" -> argument()
                name == "cancel" -> argument().map { "$it\u0336" }.joinToString("")
                else -> symbols[name] ?: name
            }
        }
    }
}
