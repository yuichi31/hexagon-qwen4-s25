package org.hexagonqwen4.hexa.data

import android.content.Context
import android.content.SharedPreferences
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class Reasoning(val key: String, val label: String, val thinkBudget: Int) {
    Off("off", "Off", 0),
    Low("low", "Low", 1024),
    High("high", "High", 0);

    val think: Boolean get() = this != Off

    companion object {
        fun of(key: String?) = entries.firstOrNull { it.key == key } ?: Off
    }
}

/** Idle auto-kill. The engine's own watchdog also unloads after 5 minutes idle, so nothing longer is offered. */
enum class IdleKill(val key: String, val label: String, val minutes: Int) {
    OneMin("1m", "1 min", 1),
    TwoMin("2m", "2 min", 2),
    FiveMin("5m", "5 min", 5),
    ScreenOff("screen", "Screen off", 0);

    companion object {
        fun of(key: String?) = entries.firstOrNull { it.key == key } ?: FiveMin
    }
}

enum class ThemeMode(val key: String, val label: String) {
    Dark("dark", "Dark"), Light("light", "Light"), System("system", "System");

    companion object {
        fun of(key: String?) = entries.firstOrNull { it.key == key } ?: Dark
    }
}

/** What to do when you send a message while a laptop request is using the engine. */
enum class LaptopPolicy(val key: String, val label: String) {
    Queue("queue", "Wait"), Preempt("preempt", "Interrupt");

    companion object {
        fun of(key: String?) = entries.firstOrNull { it.key == key } ?: Queue
    }
}

enum class Sampling(val label: String, val temp: Float) {
    Precise("Precise", 0.0f), Balanced("Balanced", 0.6f), Creative("Creative", 0.85f);

    companion object {
        fun of(temp: Float) = when {
            temp < 0.20f -> Precise
            temp <= 0.72f -> Balanced
            else -> Creative
        }
    }
}

/**
 * App preferences, kept in the same "hexa_prefs" file (and keys) the old UI used so an in-place
 * upgrade keeps your choices.
 */
/** Chat text size, applied on top of the phone's own font size. */
enum class TextSize(val key: String, val label: String, val scale: Float) {
    Small("s", "Small", 0.9f), Default("m", "Default", 1.0f), Large("l", "Large", 1.12f), Larger("xl", "Larger", 1.25f);
    companion object {
        fun of(key: String?) = entries.firstOrNull { it.key == key } ?: Default
    }
}

class Prefs(context: Context) {
    private val sp: SharedPreferences = context.getSharedPreferences("hexa_prefs", Context.MODE_PRIVATE)

    private val _reasoning = MutableStateFlow(
        if (sp.contains("reasoning")) Reasoning.of(sp.getString("reasoning", "off"))
        else if (sp.getBoolean("think", false)) Reasoning.High else Reasoning.Off
    )
    val reasoning: StateFlow<Reasoning> = _reasoning.asStateFlow()

    private val _sampling = MutableStateFlow(Sampling.of(sp.getFloat("temp", 0.60f)))
    val sampling: StateFlow<Sampling> = _sampling.asStateFlow()

    private val _web = MutableStateFlow(sp.getBoolean("tool_web", true))
    val web: StateFlow<Boolean> = _web.asStateFlow()
    private val _files = MutableStateFlow(sp.getBoolean("tool_files", true))
    val files: StateFlow<Boolean> = _files.asStateFlow()
    private val _shell = MutableStateFlow(sp.getBoolean("tool_shell", true))
    val shell: StateFlow<Boolean> = _shell.asStateFlow()

    private val _loopMode = MutableStateFlow(sp.getString("loop_mode", "off").let { if (it == "auto" || it == "t3") it else "off" })
    val loopMode: StateFlow<String> = _loopMode.asStateFlow()

    private val _idleKill = MutableStateFlow(IdleKill.of(sp.getString("idle_kill", null)))
    val idleKill: StateFlow<IdleKill> = _idleKill.asStateFlow()

    private val _theme = MutableStateFlow(ThemeMode.of(sp.getString("theme", null)))
    val theme: StateFlow<ThemeMode> = _theme.asStateFlow()

    private val _laptopPolicy = MutableStateFlow(LaptopPolicy.of(sp.getString("laptop_policy", null)))
    val laptopPolicy: StateFlow<LaptopPolicy> = _laptopPolicy.asStateFlow()

    var lastSession: String
        get() = sp.getString("last_session", "") ?: ""
        set(v) { sp.edit().putString("last_session", v).apply() }

    private val drafts = context.getSharedPreferences("hexa_drafts", Context.MODE_PRIVATE)
    fun draft(sid: String): String = drafts.getString(sid, "") ?: ""
    fun setDraft(sid: String, text: String) {
        val e = drafts.edit()
        if (text.isBlank()) e.remove(sid) else e.putString(sid, text.take(20_000))
        e.apply()
    }

    private val _textSize = MutableStateFlow(TextSize.of(sp.getString("text_size", null)))
    val textSize: StateFlow<TextSize> = _textSize.asStateFlow()
    fun setTextSize(v: TextSize) { _textSize.value = v; sp.edit().putString("text_size", v.key).apply() }

    /** After a message sent by voice, read the reply aloud: a hands-free conversation. */
    private val _speakAfterVoice = MutableStateFlow(sp.getBoolean("speak_after_voice", true))
    val speakAfterVoice: StateFlow<Boolean> = _speakAfterVoice.asStateFlow()
    fun setSpeakAfterVoice(v: Boolean) { _speakAfterVoice.value = v; sp.edit().putBoolean("speak_after_voice", v).apply() }

    /** Pinned chats stay at the top of the list. */
    private val _pinned = MutableStateFlow(sp.getStringSet("pinned", emptySet())!!.toSet())
    val pinned: StateFlow<Set<String>> = _pinned.asStateFlow()
    fun setPinned(id: String, on: Boolean) {
        val next = if (on) _pinned.value + id else _pinned.value - id
        _pinned.value = next
        sp.edit().putStringSet("pinned", HashSet(next)).apply()
    }

    /** Last app version whose "What's new" was shown; 0 on a fresh install. */
    var seenWhatsNew: Int
        get() = sp.getInt("whats_new_seen", 0)
        set(v) { sp.edit().putInt("whats_new_seen", v).apply() }

    fun setReasoning(v: Reasoning) { _reasoning.value = v; sp.edit().putString("reasoning", v.key).putBoolean("think", v.think).apply() }
    fun setSampling(v: Sampling) { _sampling.value = v; sp.edit().putFloat("temp", v.temp).apply() }
    fun setWeb(v: Boolean) { _web.value = v; sp.edit().putBoolean("tool_web", v).apply() }
    fun setFiles(v: Boolean) { _files.value = v; sp.edit().putBoolean("tool_files", v).apply() }
    fun setShell(v: Boolean) { _shell.value = v; sp.edit().putBoolean("tool_shell", v).apply() }
    fun setLoopMode(v: String) { _loopMode.value = v; sp.edit().putString("loop_mode", v).apply() }
    fun setIdleKill(v: IdleKill) { _idleKill.value = v; sp.edit().putString("idle_kill", v.key).apply() }
    fun setTheme(v: ThemeMode) { _theme.value = v; sp.edit().putString("theme", v.key).apply() }
    fun setLaptopPolicy(v: LaptopPolicy) { _laptopPolicy.value = v; sp.edit().putString("laptop_policy", v.key).apply() }
}
