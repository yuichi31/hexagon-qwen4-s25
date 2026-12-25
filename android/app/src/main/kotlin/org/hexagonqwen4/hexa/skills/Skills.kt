package org.hexagonqwen4.hexa.skills

import androidx.compose.runtime.Immutable
import org.hexagonqwen4.hexa.data.Reasoning
import org.json.JSONArray
import org.json.JSONObject

/**
 * A skill is a Markdown playbook with a small frontmatter header (Claude-style SKILL.md):
 *
 *     ---
 *     name: deep-research          # id, also the load_skill name
 *     title: Deep research         # shown in the app
 *     description: One line on when to use it.
 *     command: research            # typed as /research
 *     think: low                   # optional suggested thinking level (off | low | high)
 *     max_rounds: 16               # optional tool-round budget for a turn using this skill
 *     mode: always                 # optional: always in the system prompt instead of on demand
 *     ---
 *     # Body sent to the model
 *
 * Only name + description sit in the system prompt; the body is sent when the skill is used.
 */
@Immutable
data class Skill(
    val id: String,
    val title: String,
    val description: String,
    val command: String,
    val body: String,
    val think: Reasoning? = null,
    val maxRounds: Int = DEFAULT_ROUNDS,
    val builtIn: Boolean = false,
    val enabled: Boolean = true,
    val always: Boolean = false,
    val fileName: String? = null,
    /** True for a workspace skill that replaces a built-in with the same name. */
    val overridesBuiltIn: Boolean = false,
) {
    companion object {
        const val DEFAULT_ROUNDS = 8
    }
}

object SkillParser {
    data class Split(val meta: Map<String, String>, val body: String)

    fun split(text: String): Split {
        val t = text.replace("\r\n", "\n").trimStart('\uFEFF')
        val lines = t.split('\n')
        if (lines.isEmpty() || lines[0].trim() != "---") return Split(emptyMap(), t.trim())
        val meta = LinkedHashMap<String, String>()
        var i = 1
        while (i < lines.size && lines[i].trim() != "---") {
            val l = lines[i]
            val c = l.indexOf(':')
            if (c > 0 && !l.startsWith(" ") && !l.startsWith("\t")) {
                val k = l.substring(0, c).trim().lowercase()
                val v = l.substring(c + 1).trim().removeSurrounding("\"").removeSurrounding("'")
                if (k.isNotEmpty()) meta[k] = v
            }
            i++
        }
        if (i >= lines.size) return Split(emptyMap(), t.trim()) // unterminated header: treat all as body
        return Split(meta, lines.drop(i + 1).joinToString("\n").trim())
    }

    fun slug(raw: String): String {
        val s = raw.trim().lowercase().removeSuffix(".md")
        val sb = StringBuilder()
        var dash = false
        for (ch in s) {
            if (ch in 'a'..'z' || ch in '0'..'9') { sb.append(ch); dash = false }
            else if (!dash && sb.isNotEmpty()) { sb.append('-'); dash = true }
        }
        return sb.toString().trimEnd('-')
    }

    /** Parses a skill file. Returns null when it has no usable body. */
    fun parse(
        text: String,
        fallbackName: String,
        builtIn: Boolean,
        enabled: Boolean = true,
        fileName: String? = null,
    ): Skill? {
        val (meta, body) = split(text)
        if (body.isBlank()) return null
        val id = slug(meta["name"].orEmpty()).ifEmpty { slug(fallbackName) }.ifEmpty { return null }
        val heading = body.lineSequence().map { it.trim() }.firstOrNull { it.startsWith("#") }
            ?.trimStart('#')?.trim().orEmpty()
        val title = meta["title"]?.takeIf { it.isNotBlank() }
            ?: heading.ifEmpty { id.replace('-', ' ').replaceFirstChar { it.uppercase() } }
        val description = meta["description"]?.takeIf { it.isNotBlank() } ?: firstSentence(body)
        val command = slug(meta["command"].orEmpty()).ifEmpty { id }
        val think = when (meta["think"]?.lowercase()) {
            "off", "none" -> Reasoning.Off
            "low", "brief" -> Reasoning.Low
            "high", "deep" -> Reasoning.High
            else -> null
        }
        val rounds = meta["max_rounds"]?.toIntOrNull()?.coerceIn(1, 32) ?: Skill.DEFAULT_ROUNDS
        return Skill(
            id = id, title = title, description = description.take(200), command = command, body = body,
            think = think, maxRounds = rounds, builtIn = builtIn, enabled = enabled,
            always = meta["mode"]?.lowercase() == "always", fileName = fileName,
        )
    }

    private fun firstSentence(body: String): String {
        val line = body.lineSequence().map { it.trim() }
            .firstOrNull { it.isNotEmpty() && !it.startsWith("#") && !it.startsWith("---") }.orEmpty()
        val end = line.indexOfAny(charArrayOf('.', '!', '?'))
        val s = if (end in 20..199) line.substring(0, end + 1) else line
        return s.take(160).ifEmpty { "Custom skill." }
    }

    /** Template for a new workspace skill. */
    fun template(title: String): String {
        val id = slug(title).ifEmpty { "my-skill" }
        return "---\nname: $id\ndescription: One line on when the model should use this skill.\ncommand: $id\n---\n# $title\n\n" +
            "Write the instructions here: the steps to follow, rules, and the output format.\n"
    }
}

enum class StepState { Pending, Active, Done }

@Immutable
data class PlanStep(val text: String, val state: StepState)

/** Parses the update_plan tool's `steps` argument (checklist lines or a JSON array). */
object PlanParser {
    private const val MAX_STEPS = 12
    private val bullet = Regex("^\\s*(?:[-*•]|\\d{1,2}[.)])\\s+")
    private val box = Regex("^\\[(.?)]\\s*")

    fun parse(raw: String): List<PlanStep> {
        val t = raw.trim()
        if (t.isEmpty()) return emptyList()
        // A JSON array (["a", "b"] or [{"step": ...}]) rather than a "[x] step" checklist line.
        if (t.startsWith("[") && !box.containsMatchIn(t.lineSequence().first())) {
            parseJson(t)?.let { return it }
        }
        return t.lineSequence().mapNotNull { line ->
            var s = line.trim()
            if (s.isEmpty()) return@mapNotNull null
            s = s.replace(bullet, "")
            var state = StepState.Pending
            box.find(s)?.let { m ->
                state = when (m.groupValues[1].lowercase()) {
                    "x", "✓", "✔" -> StepState.Done
                    ">", "~", "-", "*", "o" -> StepState.Active
                    else -> StepState.Pending
                }
                s = s.substring(m.range.last + 1)
            }
            when {
                s.startsWith("✅") -> { state = StepState.Done; s = s.removePrefix("✅") }
                s.startsWith("⏳") || s.startsWith("▶") -> { state = StepState.Active; s = s.drop(1) }
            }
            val lower = s.lowercase()
            if (lower.endsWith("(done)")) { state = StepState.Done; s = s.dropLast(6) }
            else if (lower.endsWith("(in progress)")) { state = StepState.Active; s = s.dropLast(13) }
            s = s.trim().trimEnd('.').trim()
            if (s.isEmpty()) null else PlanStep(s.take(120), state)
        }.take(MAX_STEPS).toList()
    }

    private fun parseJson(t: String): List<PlanStep>? = try {
        val arr = JSONArray(t)
        (0 until minOf(arr.length(), MAX_STEPS)).mapNotNull { i ->
            when (val v = arr.get(i)) {
                is String -> parse(v).firstOrNull()
                is JSONObject -> {
                    val text = listOf("step", "text", "title", "content", "task").firstNotNullOfOrNull { k -> v.optString(k, "").takeIf { it.isNotBlank() } }
                    val st = (v.optString("status", "").ifEmpty { v.optString("state", "") }).lowercase()
                    val done = v.optBoolean("done", false)
                    text?.let {
                        PlanStep(it.trim().take(120), when {
                            done || st in setOf("done", "complete", "completed", "finished") -> StepState.Done
                            st in setOf("in_progress", "in-progress", "active", "doing", "current", "started") -> StepState.Active
                            else -> StepState.Pending
                        })
                    }
                }
                else -> null
            }
        }.takeIf { it.isNotEmpty() }
    } catch (_: Exception) { null }

    /** Short tool result for the model, so it knows the update landed and what is next. */
    fun ack(steps: List<PlanStep>): String {
        if (steps.isEmpty()) return "Error: no steps found. Send one step per line, e.g. \"[ ] Search sources\"."
        val done = steps.count { it.state == StepState.Done }
        val next = steps.firstOrNull { it.state == StepState.Active } ?: steps.firstOrNull { it.state == StepState.Pending }
        return if (next == null) "Plan updated: all ${steps.size} steps done."
        else "Plan updated: $done of ${steps.size} done. Next: ${next.text}"
    }

    fun encode(steps: List<PlanStep>): String = steps.joinToString("\n") {
        val m = when (it.state) { StepState.Done -> 'x'; StepState.Active -> '>'; StepState.Pending -> ' ' }
        "$m|${it.text.replace('\n', ' ')}"
    }

    fun decode(s: String?): List<PlanStep> {
        if (s.isNullOrBlank()) return emptyList()
        return s.split('\n').mapNotNull { l ->
            if (l.length < 2 || l[1] != '|') return@mapNotNull null
            val st = when (l[0]) { 'x' -> StepState.Done; '>' -> StepState.Active; else -> StepState.Pending }
            PlanStep(l.substring(2), st)
        }
    }
}
