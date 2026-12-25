package org.hexagonqwen4.hexa.skills

import org.hexagonqwen4.hexa.AgentTools
import org.hexagonqwen4.hexa.chat.ChatMessage

/**
 * Prompt side of the agent harness. Two ideas keep it cheap on a phone that prefills ~54 tok/s:
 * skills load lazily (only a one-line index is in the system prompt), and the system prompt is
 * sent once per context (the engine keeps it in the KV checkpoint).
 */
object Harness {
    const val LOAD_SKILL = "load_skill"
    const val UPDATE_PLAN = "update_plan"

    private const val LOAD_SKILL_SCHEMA =
        "{\"type\":\"function\",\"function\":{\"name\":\"load_skill\",\"description\":\"Load a skill's full instructions before doing a task it covers.\"," +
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"Skill name from the Skills list\"}},\"required\":[\"name\"]}}}"

    private const val UPDATE_PLAN_SCHEMA =
        "{\"type\":\"function\",\"function\":{\"name\":\"update_plan\",\"description\":\"Show or update your step-by-step plan for a multi-step task. Send the full list every time.\"," +
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"steps\":{\"type\":\"string\",\"description\":\"One step per line: [x] done, [>] in progress, [ ] pending. Example: [x] Search sources\\n[>] Read the best two\\n[ ] Write the report\"}},\"required\":[\"steps\"]}}}"

    const val PLANNING =
        "# Planning\nFor tasks with 3 or more steps, call update_plan with your steps before you start, and again as you finish each one. Skip it for simple questions."

    fun skillIndex(skills: List<Skill>): String = buildString {
        append("# Skills\n")
        append("Skills are expert playbooks. When a request clearly fits one, call load_skill with its name first, then follow it. Don't load one for simple questions.\n")
        skills.forEach { append("- ").append(it.id).append(": ").append(it.description).append('\n') }
    }.trimEnd()

    /** System prompt for a fresh context: custom instructions, always-on skills, skill index, planning, tools. */
    fun systemPrompt(
        custom: String,
        always: List<Skill>,
        onDemand: List<Skill>,
        web: Boolean,
        files: Boolean,
        shell: Boolean,
    ): String {
        val base = buildString {
            if (custom.isNotBlank()) append(custom.trim())
            always.forEach { s ->
                if (isNotEmpty()) append("\n\n")
                append(s.body.trim())
            }
            if (onDemand.isNotEmpty()) {
                if (isNotEmpty()) append("\n\n")
                append(skillIndex(onDemand))
            }
            if (isNotEmpty()) append("\n\n")
            append(PLANNING)
        }
        val extra = buildList {
            if (onDemand.isNotEmpty()) add(LOAD_SKILL_SCHEMA)
            add(UPDATE_PLAN_SCHEMA)
        }
        return AgentTools.composeSystemPrompt(base, web, files, shell, extra)
    }

    fun statusNote(online: Boolean, web: Boolean, files: Boolean): String =
        "[Status] Network: ${if (online) "online" else "offline"}. Web tools: ${if (web && online) "available" else "unavailable"}. " +
            "File tools: ${if (files) "available" else "unavailable"}."

    /** What the model receives for a skill, as a load_skill result or inside a user turn. */
    fun skillPayload(skill: Skill, status: String): String =
        "<skill name=\"${skill.id}\">\n${skill.body.trim()}\n</skill>\n$status"

    /**
     * Wraps a user prompt for a skill picked by chip or /command. The full playbook is sent only
     * when it isn't already in the engine's context; otherwise a one-line reminder.
     */
    fun wrapPrompt(prompt: String, skill: Skill, inject: Boolean, status: String): String =
        if (inject) "Use the ${skill.title} skill for my request.\n${skillPayload(skill, status)}\n\nMy request:\n$prompt"
        else "(Skill: ${skill.title})\n$prompt"

    /**
     * Skill ids whose instructions the engine already holds for the next turn: injected into a user
     * turn or loaded by the model since the last fresh context.
     */
    fun skillsInContext(history: List<ChatMessage>): Set<String> {
        val start = history.indexOfLast { it.isUser && it.freshContext }.coerceAtLeast(0)
        val out = HashSet<String>()
        for (m in history.subList(start, history.size)) {
            if (m.isUser && m.skillInjected && m.skillId != null) out += m.skillId
            if (!m.isUser && m.loadedSkill != null && m.committed) out += m.loadedSkill
        }
        return out
    }

    /** Leading "/command rest" in a message. Returns (command, rest) or null. */
    fun parseCommand(text: String): Pair<String, String>? {
        val t = text.trimStart()
        if (!t.startsWith("/") || t.length < 2) return null
        val end = t.indexOfFirst { it.isWhitespace() }.let { if (it < 0) t.length else it }
        val cmd = t.substring(1, end).lowercase()
        if (cmd.isEmpty() || !cmd.all { it.isLetterOrDigit() || it == '-' }) return null
        return cmd to t.substring(end).trim()
    }
}

/** What load_skill returns to the turn loop. [id] is null when the name matched nothing. */
data class SkillLoad(val id: String?, val title: String, val text: String, val maxRounds: Int)
