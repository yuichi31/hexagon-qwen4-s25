package org.hexagonqwen4.hexa.chat

import androidx.compose.runtime.Immutable
import org.hexagonqwen4.hexa.SessionStore
import org.hexagonqwen4.hexa.skills.PlanParser
import org.hexagonqwen4.hexa.skills.PlanStep

@Immutable
data class ToolStep(
    val label: String,
    val kind: String,
    val result: String? = null,
    val running: Boolean = false,
    val denied: Boolean = false,
)

@Immutable
data class ChatMessage(
    val id: Long,
    val isUser: Boolean,
    val text: String,
    val think: String = "",
    val thinkMs: Long = 0,
    val imagePath: String? = null,
    val docName: String? = null,
    val docText: String? = null,
    val tools: List<ToolStep> = emptyList(),
    val tokS: Double = 0.0,
    val prefillTokS: Double = 0.0,
    val tokens: Int = 0,
    val loopTAvg: Double = 0.0,
    val stopped: Boolean = false,
    /** False when the engine never finished this turn (nothing to rewind). */
    val committed: Boolean = true,
    /** User turn: skill picked by chip or /command, whether its playbook was sent, fresh context. */
    val skillId: String? = null,
    val skillInjected: Boolean = false,
    val freshContext: Boolean = false,
    /** Assistant turn: skill the model loaded itself, and its plan checklist. */
    val loadedSkill: String? = null,
    val plan: List<PlanStep> = emptyList(),
    /** Set on a failed reply; not persisted. */
    val error: String? = null,
) {
    fun toStore(): SessionStore.Message {
        val toolLog = tools.joinToString("\n") { if (it.denied) "${it.label} (denied)" else it.label }
        return SessionStore.Message(isUser, text, think, tokS, imagePath, toolLog, loopTAvg).also {
            it.docName = docName
            it.docText = docText
            it.thinkMs = thinkMs
            it.prefillTokS = prefillTokS
            it.tokens = tokens
            it.stopped = stopped
            it.committed = committed
            it.skillId = skillId
            it.skillInjected = skillInjected
            it.freshContext = freshContext
            it.loadedSkill = loadedSkill
            it.plan = if (plan.isEmpty()) null else PlanParser.encode(plan)
        }
    }

    companion object {
        fun fromStore(id: Long, m: SessionStore.Message): ChatMessage {
            val tools = m.toolLog.split('\n').map { it.trim() }.filter { it.isNotEmpty() }.map { line ->
                val denied = line.endsWith(" (denied)")
                val label = if (denied) line.removeSuffix(" (denied)") else line
                ToolStep(label = label, kind = Prompts.kindOfLabel(label), denied = denied)
            }
            return ChatMessage(
                id = id,
                isUser = m.isUser,
                text = m.text ?: "",
                think = m.think ?: "",
                thinkMs = m.thinkMs,
                imagePath = m.imagePath,
                docName = m.docName,
                docText = m.docText,
                tools = tools,
                tokS = m.tokS,
                prefillTokS = m.prefillTokS,
                tokens = m.tokens,
                loopTAvg = m.loopTAvg,
                stopped = m.stopped,
                committed = m.committed,
                skillId = m.skillId,
                skillInjected = m.skillInjected,
                freshContext = m.freshContext,
                loadedSkill = m.loadedSkill,
                plan = PlanParser.decode(m.plan),
            )
        }
    }
}

/** What the in-flight reply is doing right now, for the inline status line. */
sealed interface LivePhase {
    data object Connecting : LivePhase
    data object WaitingForLaptop : LivePhase
    data object Waking : LivePhase
    data object ReadingImage : LivePhase
    data class Reading(val done: Int, val total: Int) : LivePhase
    data object Thinking : LivePhase
    data object Writing : LivePhase
    data class Tool(val label: String) : LivePhase
    data object Approval : LivePhase
}

@Immutable
data class ApprovalRequest(val title: String, val detail: String)

/** The reply being streamed. Published at most every ~50 ms so the UI never chases single tokens. */
@Immutable
data class LiveTurn(
    val id: Long,
    val sessionId: String,
    val text: String = "",
    val think: String = "",
    val thinkStartMs: Long = 0,
    val thinkEndMs: Long = 0,
    val tools: List<ToolStep> = emptyList(),
    val phase: LivePhase = LivePhase.Connecting,
    val approval: ApprovalRequest? = null,
    val liveTokS: Double = 0.0,
    val plan: List<PlanStep> = emptyList(),
)

sealed interface Attachment {
    val name: String
    data class Image(val img: org.hexagonqwen4.hexa.ImageHelper.LoadedImage) : Attachment {
        override val name: String get() = img.name ?: "Image"
    }
    data class Doc(override val name: String, val text: String, val bytes: Int) : Attachment
}

@Immutable
data class SessionRow(
    val id: String,
    val title: String,
    val updatedAt: Long,
    val archived: Boolean,
    val hasCheckpoint: Boolean,
    val pinned: Boolean = false,
)

/** Builds the exact text sent to the engine for a user turn (shared by send, regenerate and edit). */
object Prompts {
    fun displayText(text: String, docName: String?): String =
        if (docName == null) text else if (text.isEmpty()) "" else text

    fun prompt(text: String, docName: String?, docText: String?, hasImage: Boolean): String = when {
        hasImage -> text.ifEmpty { "What do you see in this image?" }
        docName != null && docText != null ->
            "[Attached document: $docName]\n$docText" +
                (if (text.isEmpty()) "\n\nPlease summarize this document concisely." else "\n\n$text")
        else -> text
    }

    fun kindOfLabel(label: String): String = when {
        label.startsWith("Web search") -> "web_search"
        label.startsWith("Fetch page") -> "web_fetch"
        label.startsWith("Folder") -> "list_dir"
        label.startsWith("Read file") -> "read_file"
        label.startsWith("Search files") -> "search_files"
        label.startsWith("Write file") -> "write_file"
        label.startsWith("Shell") -> "shell"
        label.startsWith("Using skill") -> "skill"
        else -> "tool"
    }
}
