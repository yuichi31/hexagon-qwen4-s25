package org.hexagonqwen4.hexa

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import org.hexagonqwen4.hexa.chat.ChatMessage
import org.hexagonqwen4.hexa.chat.TurnRunner
import org.hexagonqwen4.hexa.data.ChatRequest
import org.hexagonqwen4.hexa.data.Reasoning
import org.hexagonqwen4.hexa.data.StreamEvent
import org.hexagonqwen4.hexa.skills.Harness
import org.hexagonqwen4.hexa.skills.PlanParser
import org.hexagonqwen4.hexa.skills.PlanStep
import org.hexagonqwen4.hexa.skills.Skill
import org.hexagonqwen4.hexa.skills.SkillLoad
import org.hexagonqwen4.hexa.skills.SkillParser
import org.hexagonqwen4.hexa.skills.StepState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class SkillParserTest {
    @Test fun parsesFrontmatter() {
        val s = SkillParser.parse(
            "---\nname: Trip Planner\ntitle: Trips\ndescription: \"Plans trips.\"\ncommand: trip\nthink: high\nmax_rounds: 12\n---\n# Heading\nBody",
            "x.md", builtIn = false,
        )!!
        assertEquals("trip-planner", s.id); assertEquals("Trips", s.title); assertEquals("Plans trips.", s.description)
        assertEquals("trip", s.command); assertEquals(Reasoning.High, s.think); assertEquals(12, s.maxRounds)
        assertEquals("# Heading\nBody", s.body); assertFalse(s.always)
    }

    @Test fun plainMarkdownStillWorks() {
        val s = SkillParser.parse("# Meeting notes\n\nTurn rough notes into decisions and action items. Keep it short.", "meeting-notes.md", builtIn = false)!!
        assertEquals("meeting-notes", s.id); assertEquals("Meeting notes", s.title)
        assertEquals("Turn rough notes into decisions and action items.", s.description)
        assertEquals("meeting-notes", s.command); assertEquals(Skill.DEFAULT_ROUNDS, s.maxRounds)
    }

    @Test fun emptyBodyIsRejectedAndModeAlwaysIsRead() {
        assertNull(SkillParser.parse("---\nname: x\n---\n", "x.md", builtIn = false))
        assertTrue(SkillParser.parse("---\nname: x\nmode: always\n---\nDo it.", "x.md", builtIn = false)!!.always)
    }

    @Test fun templateParsesBack() {
        val s = SkillParser.parse(SkillParser.template("Daily standup"), "daily-standup.md", builtIn = false)!!
        assertEquals("daily-standup", s.id); assertEquals("daily-standup", s.command)
    }

    /** Every shipped skill must parse, have a unique id and command, and stay cheap to prefill. */
    @Test fun builtInSkillsAreValidAndLean() {
        val dir = File("src/main/assets/skills")
        val files = dir.listFiles { f -> f.name.endsWith(".md") }!!.sortedBy { it.name }
        assertEquals(listOf("deep-research", "design", "socratic-tutor", "travel-kit", "writing-editor"), files.map { it.nameWithoutExtension })
        val skills = files.map { SkillParser.parse(it.readText(), it.name, builtIn = true)!! }
        assertEquals(skills.size, skills.map { it.id }.toSet().size)
        assertEquals(skills.size, skills.map { it.command }.toSet().size)
        for (s in skills) {
            assertEquals(s.id, File(dir, s.id + ".md").nameWithoutExtension)
            assertTrue("${s.id} description", s.description.length in 20..160)
            // ~4 chars per token at ~54 tok/s prefill: keep each playbook under ~15 s to read.
            assertTrue("${s.id} body is ${s.body.length} chars", s.body.length <= 3200)
            assertFalse("${s.id} leaks frontmatter", s.body.contains("source:"))
        }
        assertEquals(16, skills.first { it.id == "deep-research" }.maxRounds)
    }
}

class PlanParserTest {
    @Test fun checklistLines() {
        val p = PlanParser.parse("1. [x] Search sources\n- [>] Read the best two\n* [ ] Write the report.\n\n[ ] Check citations")
        assertEquals(
            listOf(PlanStep("Search sources", StepState.Done), PlanStep("Read the best two", StepState.Active),
                PlanStep("Write the report", StepState.Pending), PlanStep("Check citations", StepState.Pending)),
            p,
        )
    }

    @Test fun jsonArrays() {
        assertEquals(listOf("a", "b"), PlanParser.parse("[\"a\", \"b\"]").map { it.text })
        val p = PlanParser.parse("[{\"step\":\"Find flights\",\"status\":\"completed\"},{\"text\":\"Pick hotel\",\"status\":\"in_progress\"},{\"title\":\"Pack\"}]")
        assertEquals(listOf(StepState.Done, StepState.Active, StepState.Pending), p.map { it.state })
    }

    @Test fun ackTellsTheModelWhatIsNext() {
        assertEquals("Plan updated: 1 of 3 done. Next: B", PlanParser.ack(PlanParser.parse("[x] A\n[ ] B\n[ ] C")))
        assertEquals("Plan updated: all 2 steps done.", PlanParser.ack(PlanParser.parse("[x] A\n[x] B")))
        assertTrue(PlanParser.ack(emptyList()).startsWith("Error"))
    }

    @Test fun encodeDecodeRoundTrip() {
        val p = PlanParser.parse("[x] A\n[>] B\n[ ] C")
        assertEquals(p, PlanParser.decode(PlanParser.encode(p)))
        assertTrue(PlanParser.decode(null).isEmpty())
    }
}

class HarnessPromptTest {
    private val research = Skill("deep-research", "Deep research", "Researches with citations.", "research", "# Deep research\nDo it well.", maxRounds = 16)
    private val tutor = Skill("socratic-tutor", "Socratic tutor", "Teaches by questioning.", "tutor", "Ask one question.")

    @Test fun systemPromptListsSkillsLazily() {
        val sp = Harness.systemPrompt("Be concise.", emptyList(), listOf(research, tutor), web = true, files = false, shell = false)
        assertTrue(sp.startsWith("Be concise."))
        assertTrue(sp.contains("- deep-research: Researches with citations."))
        assertFalse("bodies must not be eager", sp.contains("Do it well."))
        assertTrue(sp.contains("\"name\":\"load_skill\"")); assertTrue(sp.contains("\"name\":\"update_plan\"")); assertTrue(sp.contains("\"name\":\"web_search\""))
        assertTrue(sp.contains("<tool_call>"))
    }

    @Test fun alwaysSkillsAreEagerAndNoIndexWithoutOnDemand() {
        val sp = Harness.systemPrompt("", listOf(tutor.copy(always = true)), emptyList(), web = false, files = false, shell = false)
        assertTrue(sp.contains("Ask one question."))
        assertFalse(sp.contains("load_skill")); assertTrue(sp.contains("update_plan"))
    }

    @Test fun wrapInjectsOnceThenReminds() {
        val note = Harness.statusNote(online = false, web = true, files = true)
        assertEquals("[Status] Network: offline. Web tools: unavailable. File tools: available.", note)
        val first = Harness.wrapPrompt("Is lithium cheaper now?", research, inject = true, status = note)
        assertTrue(first.contains("<skill name=\"deep-research\">")); assertTrue(first.contains("Do it well.")); assertTrue(first.endsWith("Is lithium cheaper now?"))
        assertTrue(first.contains(note))
        assertEquals("(Skill: Deep research)\nAnd sodium?", Harness.wrapPrompt("And sodium?", research, inject = false, status = note))
    }

    @Test fun skillsInContextResetsAtFreshContext() {
        val h = listOf(
            ChatMessage(1, true, "q", skillId = "deep-research", skillInjected = true, freshContext = true),
            ChatMessage(2, false, "a"),
            ChatMessage(3, true, "q2", skillId = "deep-research"),
            ChatMessage(4, false, "a2", loadedSkill = "socratic-tutor"),
        )
        assertEquals(setOf("deep-research", "socratic-tutor"), Harness.skillsInContext(h))
        val afterReset = h + ChatMessage(5, true, "fresh", freshContext = true) + ChatMessage(6, false, "a3")
        assertTrue(Harness.skillsInContext(afterReset).isEmpty())
        // A load the engine never finished doesn't count.
        assertTrue(Harness.skillsInContext(listOf(ChatMessage(7, false, "", loadedSkill = "design", committed = false))).isEmpty())
    }

    @Test fun parsesCommands() {
        assertEquals("research" to "lithium prices", Harness.parseCommand("/research lithium prices"))
        assertEquals("tutor" to "", Harness.parseCommand("  /tutor"))
        assertNull(Harness.parseCommand("/ nope")); assertNull(Harness.parseCommand("hello /research")); assertNull(Harness.parseCommand("/usr/bin"))
    }
}

class HarnessLoopTest {
    private var clock = 1_000L
    private val requests = ArrayList<ChatRequest>()
    private fun done() = StreamEvent.Done(5, 12.0, 100, 3000, "off", 0.0)
    private fun call(name: String, k: String, v: String) =
        StreamEvent.ToolChunk("<function=$name>\n<parameter=$k>\n$v\n</parameter>\n</function>")

    private fun engine(vararg rounds: List<StreamEvent>): (ChatRequest) -> Flow<StreamEvent> {
        var i = 0
        return { req -> requests += req; val evs = rounds.getOrElse(i++) { listOf(done()) }; flow { for (e in evs) { clock += 10; emit(e) } } }
    }

    private val first = ChatRequest(sessionId = "s", message = "go")

    @Test fun updatePlanDrivesTheChecklist() = runBlocking {
        val lives = ArrayList<List<PlanStep>>()
        val r = TurnRunner(engine(
            listOf(call("update_plan", "steps", "[>] Search\n[ ] Write"), StreamEvent.ToolEnd, done()),
            listOf(call("update_plan", "steps", "[x] Search\n[>] Write"), StreamEvent.ToolEnd, done()),
            listOf(StreamEvent.Text("Report."), done()),
        ), { "unused" }, { clock }).run(1, "s", first, { false }, { true }, { lives += it.plan })
        assertEquals("Plan updated: 0 of 2 done. Next: Search", requests[1].message)
        assertEquals("Plan updated: 1 of 2 done. Next: Write", requests[2].message)
        assertEquals(listOf(StepState.Done, StepState.Active), r.message.plan.map { it.state })
        assertTrue(r.message.tools.isEmpty()) // plans are not tool rows
        assertTrue(lives.any { it.size == 2 })
        assertEquals("Report.", r.message.text)
    }

    @Test fun loadSkillRaisesTheRoundBudget() = runBlocking {
        val loop = listOf(call("web_search", "query", "x"), StreamEvent.ToolEnd, done())
        val r = TurnRunner(
            engine(listOf(call("load_skill", "name", "deep-research"), StreamEvent.ToolEnd, done()), *Array(20) { loop }),
            { "result" }, { clock }, maxRounds = 3,
            loadSkill = { n -> SkillLoad(n, "Deep research", "<skill name=\"$n\">PLAYBOOK</skill>", 6) },
        ).run(1, "s", first, { false }, { true }, { })
        assertTrue(requests[1].message.contains("PLAYBOOK"))
        assertEquals(6, requests.size) // budget went from 3 to the skill's 6
        assertEquals("deep-research", r.message.loadedSkill)
        assertTrue(r.message.tools.first().kind.startsWith("skill"))
    }

    @Test fun unknownSkillReportsAvailableOnes() = runBlocking {
        val r = TurnRunner(
            engine(listOf(call("load_skill", "name", "astrology"), StreamEvent.ToolEnd, done())),
            { "" }, { clock },
            loadSkill = { n -> SkillLoad(null, n, "Error: no skill named \"$n\". Available: design.", 0) },
        ).run(1, "s", first, { false }, { true }, { })
        assertTrue(requests[1].message.startsWith("Error: no skill named"))
        assertNull(r.message.loadedSkill)
        assertTrue(r.message.tools.isEmpty())
    }
}
