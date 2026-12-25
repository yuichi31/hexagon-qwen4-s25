package org.hexagonqwen4.hexa.chat

import kotlinx.coroutines.flow.Flow
import org.hexagonqwen4.hexa.AgentTools
import org.hexagonqwen4.hexa.data.ChatRequest
import org.hexagonqwen4.hexa.data.StreamEvent
import org.hexagonqwen4.hexa.skills.Harness
import org.hexagonqwen4.hexa.skills.PlanParser
import org.hexagonqwen4.hexa.skills.PlanStep
import org.hexagonqwen4.hexa.skills.Skill
import org.hexagonqwen4.hexa.skills.SkillLoad

/** Outcome of one user turn (all engine rounds, including tool calls). */
data class TurnResult(val message: ChatMessage, val reachedDone: Boolean, val error: String?)

/**
 * Runs one user turn against the engine: streams the reply, executes tool calls between rounds
 * (asking for approval where needed), and publishes throttled snapshots for the UI.
 * Pure Kotlin so the whole loop is unit-tested on the JVM with a fake engine.
 */
class TurnRunner(
    private val stream: (ChatRequest) -> Flow<StreamEvent>,
    private val executeTool: (AgentTools.ToolCall) -> String,
    private val now: () -> Long,
    private val publishMs: Long = 50L,
    private val maxRounds: Int = Skill.DEFAULT_ROUNDS,
    private val loadSkill: (String) -> SkillLoad = { SkillLoad(null, it, "Error: skills are unavailable.", 0) },
) {
    suspend fun run(
        replyId: Long,
        sessionId: String,
        first: ChatRequest,
        isStopped: () -> Boolean,
        askApproval: suspend (ApprovalRequest) -> Boolean,
        onLive: (LiveTurn) -> Unit,
        onStreamLoading: (Boolean) -> Unit = {},
        initialPhase: LivePhase = LivePhase.Connecting,
        roundCap: Int = maxRounds,
    ): TurnResult {
        val acc = Accumulator(replyId, sessionId, now, publishMs, onLive)
        acc.phase = initialPhase
        var error: String? = null
        var reachedDone = false
        var req = first
        var round = 0
        var cap = roundCap
        while (error == null && !isStopped() && round < cap) {
            round++
            acc.beginRound()
            val calls = ArrayList<String>()
            val tc = StringBuilder()
            stream(req).collect { ev ->
                when (ev) {
                    is StreamEvent.Status -> when (ev.name) {
                        "loading" -> { onStreamLoading(true); acc.phase = LivePhase.Waking; acc.publish(true) }
                        "vision" -> { onStreamLoading(false); acc.phase = LivePhase.ReadingImage; acc.publish(true) }
                        "prefill" -> { onStreamLoading(false); acc.markPrefill(0); acc.publish(true) }
                        else -> {}
                    }
                    is StreamEvent.Prefill -> {
                        onStreamLoading(false)
                        acc.markPrefill(ev.total)
                        acc.phase = LivePhase.Reading(ev.done, ev.total)
                        acc.publish()
                    }
                    is StreamEvent.Think -> { onStreamLoading(false); acc.onThink(ev.chunk); acc.publish() }
                    is StreamEvent.Text -> { onStreamLoading(false); acc.onText(ev.chunk); acc.publish() }
                    is StreamEvent.ToolChunk -> tc.append(ev.chunk)
                    StreamEvent.ToolEnd -> { tc.toString().trim().takeIf { it.isNotEmpty() }?.let(calls::add); tc.setLength(0) }
                    is StreamEvent.Done -> {
                        reachedDone = true
                        tc.toString().trim().takeIf { it.isNotEmpty() }?.let(calls::add); tc.setLength(0)
                        if (ev.tokS > 0.05) acc.tokS = ev.tokS
                        if (ev.tokens > 0) acc.tokens += ev.tokens
                        if (ev.loopTAvg > 1.01) acc.loopTAvg = ev.loopTAvg
                    }
                    is StreamEvent.Error -> error = ev.message
                }
            }
            onStreamLoading(false)
            if (error != null || isStopped() || calls.isEmpty()) break

            val reply = StringBuilder()
            for (raw in calls) {
                if (isStopped()) break
                val call = AgentTools.parseCall(raw) ?: continue
                val label = AgentTools.describeCall(call)
                val result: String = if (call.name == Harness.UPDATE_PLAN) {
                    // Harness tool: the plan is UI state, not a tool row.
                    val steps = PlanParser.parse(call.param("steps"))
                    if (steps.isNotEmpty()) acc.plan = steps
                    acc.publish(true)
                    PlanParser.ack(steps)
                } else if (call.name == Harness.LOAD_SKILL) {
                    val load = loadSkill(call.param("name").trim())
                    if (load.id != null) {
                        acc.tools += ToolStep("Using skill: ${load.title}", "skill:${load.id}", result = null)
                        acc.loadedSkill = load.id
                        cap = maxOf(cap, load.maxRounds)
                        acc.publish(true)
                    }
                    load.text
                } else if (AgentTools.needsApproval(call)) {
                    acc.approval = ApprovalRequest(AgentTools.approvalTitle(call), AgentTools.approvalDetail(call))
                    acc.phase = LivePhase.Approval
                    acc.publish(true)
                    val allowed = askApproval(acc.approval!!) && !isStopped()
                    acc.approval = null
                    if (allowed) {
                        acc.runTool(label, call.name) { executeTool(call) }
                    } else {
                        acc.tools += ToolStep(label, call.name, result = "You denied this action.", denied = true)
                        acc.publish(true)
                        "User denied this action."
                    }
                } else {
                    acc.runTool(label, call.name) { executeTool(call) }
                }
                if (reply.isNotEmpty()) reply.append("\n\n")
                if (calls.size > 1) reply.append('[').append(call.name).append("]\n")
                reply.append(result)
            }
            if (isStopped() || reply.isEmpty()) break
            req = req.copy(role = "tool", message = reply.toString(), system = null, reset = false, imageB64 = null, imageW = 0, imageH = 0)
        }
        val shownError = error?.takeIf { acc.text.isEmpty() || !reachedDone }
        val msg = acc.finish(stopped = isStopped(), error = shownError).copy(committed = reachedDone)
        return TurnResult(msg, reachedDone, error)
    }

    private class Accumulator(
        private val id: Long,
        private val sid: String,
        private val now: () -> Long,
        private val publishMs: Long,
        private val onLive: (LiveTurn) -> Unit,
    ) {
        val text = StringBuilder()
        val think = StringBuilder()
        var thinkStart = 0L
        var thinkEnd = 0L
        val tools = ArrayList<ToolStep>()
        var phase: LivePhase = LivePhase.Connecting
        var approval: ApprovalRequest? = null
        var tokS = 0.0
        var tokens = 0
        var loopTAvg = 0.0
        var plan: List<PlanStep> = emptyList()
        var loadedSkill: String? = null
        private var lastPub = Long.MIN_VALUE / 2
        private var genEvents = 0
        private var genStart = 0L
        private var prefillStart = 0L
        private var prefillTotal = 0
        private var prefillTokS = 0.0

        fun beginRound() {
            if (text.isNotEmpty() && text.last() != '\n') text.append("\n\n")
            prefillStart = 0L
            prefillTotal = 0
        }

        fun markPrefill(total: Int) {
            if (prefillStart == 0L) prefillStart = now()
            if (total > prefillTotal) prefillTotal = total
            if (phase == LivePhase.Connecting || phase == LivePhase.Waking || phase == LivePhase.WaitingForLaptop) {
                phase = LivePhase.Reading(0, total)
            }
        }

        private fun firstToken() {
            val t = now()
            if (genStart == 0L) genStart = t
            if (prefillStart > 0 && prefillTotal > 32 && prefillTokS == 0.0) {
                val secs = (t - prefillStart) / 1000.0
                if (secs > 0.05) prefillTokS = prefillTotal / secs
            }
            prefillStart = 0L
        }

        fun onThink(chunk: String) {
            firstToken()
            if (thinkStart == 0L) thinkStart = now()
            think.append(chunk)
            genEvents++
            phase = LivePhase.Thinking
        }

        fun onText(chunk: String) {
            firstToken()
            if (thinkStart != 0L && thinkEnd == 0L) thinkEnd = now()
            text.append(chunk)
            genEvents++
            phase = LivePhase.Writing
        }

        fun runTool(label: String, kind: String, exec: () -> String): String {
            tools += ToolStep(label, kind, running = true)
            val idx = tools.lastIndex
            phase = LivePhase.Tool(label)
            publish(true)
            val r = try { exec() } catch (e: Exception) { "Error: ${e.message}" }
            tools[idx] = tools[idx].copy(running = false, result = if (r.length > 2000) r.take(2000) + "\n…" else r)
            publish(true)
            return r
        }

        private fun liveRate(): Double {
            if (genStart == 0L || genEvents < 3) return 0.0
            val secs = (now() - genStart) / 1000.0
            return if (secs > 0.3) genEvents / secs else 0.0
        }

        fun publish(force: Boolean = false) {
            val t = now()
            if (!force && t - lastPub < publishMs) return
            lastPub = t
            onLive(
                LiveTurn(
                    id = id, sessionId = sid,
                    text = text.toString(), think = think.toString(),
                    thinkStartMs = thinkStart, thinkEndMs = thinkEnd,
                    tools = tools.toList(), phase = phase, approval = approval, liveTokS = liveRate(),
                    plan = plan,
                )
            )
        }

        fun finish(stopped: Boolean, error: String?): ChatMessage {
            val tEnd = if (thinkEnd != 0L) thinkEnd else if (thinkStart != 0L) now() else 0L
            return ChatMessage(
                id = id, isUser = false,
                text = text.toString().trim(),
                think = think.toString().trim(),
                thinkMs = if (thinkStart != 0L) tEnd - thinkStart else 0L,
                tools = tools.map { it.copy(running = false) },
                tokS = tokS, prefillTokS = prefillTokS, tokens = tokens, loopTAvg = loopTAvg,
                stopped = stopped && error == null,
                error = error,
                plan = plan,
                loadedSkill = loadedSkill,
            )
        }
    }
}
