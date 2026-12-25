package org.hexagonqwen4.hexa.skills

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.hexagonqwen4.hexa.WorkspaceStore

/**
 * Built-in skills ship in assets/skills; your own live in the workspace skills folder
 * (Documents/Hexa/skills). A workspace skill with the same name replaces the built-in.
 */
class SkillRegistry(private val ctx: Context, private val workspace: WorkspaceStore) {
    private val sp = ctx.getSharedPreferences("hexa_prefs", Context.MODE_PRIVATE)
    private val _skills = MutableStateFlow<List<Skill>>(emptyList())
    val skills: StateFlow<List<Skill>> = _skills.asStateFlow()

    private val builtInRaw: Map<String, String> by lazy {
        val out = LinkedHashMap<String, String>()
        val names = try { ctx.assets.list("skills")?.sorted().orEmpty() } catch (_: Exception) { emptyList() }
        for (n in names) {
            if (!n.endsWith(".md")) continue
            val text = try { ctx.assets.open("skills/$n").bufferedReader().use { it.readText() } } catch (_: Exception) { continue }
            val id = SkillParser.parse(text, n, builtIn = true)?.id ?: continue
            out[id] = text
        }
        out
    }

    init { refresh() }

    @Synchronized
    fun refresh() {
        val builtIns = builtInRaw.mapNotNull { (id, text) ->
            SkillParser.parse(text, id, builtIn = true, enabled = sp.getBoolean(KEY + id, true))
        }
        val user = try {
            workspace.listSkills().mapNotNull { item ->
                SkillParser.parse(workspace.readSkill(item.fileName), item.fileName, builtIn = false, enabled = item.enabled, fileName = item.fileName)
            }
        } catch (_: Exception) { emptyList() }.distinctBy { it.id }
        val userIds = user.map { it.id }.toSet()
        val merged = builtIns.filter { it.id !in userIds } +
            user.map { u -> if (u.id in builtInRaw) u.copy(overridesBuiltIn = true) else u }
        _skills.value = merged
    }

    fun enabled(): List<Skill> = _skills.value.filter { it.enabled }
    fun find(id: String?): Skill? = id?.let { k -> _skills.value.firstOrNull { it.id == k } }
    fun byCommand(cmd: String): Skill? = enabled().firstOrNull { it.command == cmd || it.id == cmd }

    /** Fuzzy lookup for load_skill: exact id, then command, then title. */
    fun resolve(name: String): Skill? {
        val n = SkillParser.slug(name)
        val list = enabled()
        return list.firstOrNull { it.id == n } ?: list.firstOrNull { it.command == n }
            ?: list.firstOrNull { SkillParser.slug(it.title) == n }
    }

    fun setEnabled(skill: Skill, on: Boolean) {
        if (skill.builtIn) sp.edit().putBoolean(KEY + skill.id, on).apply()
        else skill.fileName?.let { workspace.setSkillEnabled(it, on) }
        refresh()
    }

    fun builtInSource(id: String): String? = builtInRaw[id]

    /** Copies a built-in into your skills folder so you can edit it; the copy then takes over. */
    fun customize(id: String): String? {
        val raw = builtInRaw[id] ?: return null
        val item = workspace.createSkill(id, raw)
        refresh()
        return item.fileName
    }

    fun load(name: String, status: String): SkillLoad {
        val s = resolve(name)
            ?: return SkillLoad(null, name, "Error: no skill named \"$name\". Available: " + enabled().joinToString { it.id } + ".", 0)
        return SkillLoad(s.id, s.title, Harness.skillPayload(s, status), s.maxRounds)
    }

    private companion object { const val KEY = "skill_builtin_on:" }
}
