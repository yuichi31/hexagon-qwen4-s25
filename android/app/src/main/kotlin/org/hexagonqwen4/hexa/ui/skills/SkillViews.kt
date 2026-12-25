package org.hexagonqwen4.hexa.ui.skills

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.EditNote
import androidx.compose.material.icons.outlined.Luggage
import androidx.compose.material.icons.outlined.Palette
import androidx.compose.material.icons.outlined.School
import androidx.compose.material.icons.outlined.TravelExplore
import androidx.compose.material3.Icon
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import org.hexagonqwen4.hexa.skills.PlanStep
import org.hexagonqwen4.hexa.skills.Skill
import org.hexagonqwen4.hexa.skills.StepState
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType

fun skillIcon(id: String?): ImageVector = when (id) {
    "deep-research" -> Icons.Outlined.TravelExplore
    "socratic-tutor" -> Icons.Outlined.School
    "design" -> Icons.Outlined.Palette
    "writing-editor" -> Icons.Outlined.EditNote
    "travel-kit" -> Icons.Outlined.Luggage
    else -> Icons.Outlined.AutoAwesome
}

/** Composer chip. Off: "Skills" opens the picker. On: the skill's name, tap to change, × to clear. */
@Composable
fun SkillChip(active: Skill?, onOpen: () -> Unit, onClear: () -> Unit) {
    val c = Hexa.colors
    val shape = RoundedCornerShape(20.dp)
    Row(
        Modifier
            .minimumInteractiveComponentSize()
            .heightIn(min = 40.dp)
            .clip(shape)
            .background(if (active != null) c.raised else Color.Transparent)
            .border(1.dp, c.line, shape)
            .clickable(role = Role.Button, onClickLabel = "Choose a skill", onClick = onOpen)
            .padding(start = 10.dp, end = if (active != null) 2.dp else 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(skillIcon(active?.id), null, tint = if (active != null) c.ink else c.inkMuted, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(6.dp))
        Text(
            active?.title ?: "Skills",
            style = HexaType.label,
            color = if (active != null) c.ink else c.inkMuted,
            maxLines = 1, overflow = TextOverflow.Ellipsis,
            modifier = Modifier.widthIn(max = 120.dp),
        )
        if (active != null) {
            Box(
                Modifier
                    .size(36.dp)
                    .clip(CircleShape)
                    .clickable(role = Role.Button, onClickLabel = "Stop using ${active.title}", onClick = onClear)
                    .semantics { contentDescription = "Stop using ${active.title}" },
                contentAlignment = Alignment.Center,
            ) { Icon(Icons.Outlined.Close, null, tint = c.inkMuted, modifier = Modifier.size(16.dp)) }
        }
    }
}

/** Shown above the composer while you type "/…". */
@Composable
fun SlashSuggestions(matches: List<Skill>, onPick: (Skill) -> Unit, modifier: Modifier = Modifier) {
    val c = Hexa.colors
    Column(
        modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(20.dp))
            .background(c.surface)
            .border(1.dp, c.line, RoundedCornerShape(20.dp))
            .padding(vertical = 6.dp)
    ) {
        if (matches.isEmpty()) {
            Text(
                "No skill with that command. Type / to see them all.",
                style = HexaType.small, color = c.inkMuted, modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
            )
        }
        matches.take(6).forEach { s ->
            Row(
                Modifier
                    .fillMaxWidth()
                    .heightIn(min = 52.dp)
                    .clickable { onPick(s) }
                    .padding(horizontal = 16.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Icon(skillIcon(s.id), null, tint = c.inkMuted, modifier = Modifier.size(22.dp))
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.Bottom) {
                        Text("/${s.command}", style = HexaType.label.copy(fontWeight = FontWeight.SemiBold), color = c.ink)
                        Spacer(Modifier.width(8.dp))
                        Text(s.title, style = HexaType.caption, color = c.inkMuted, maxLines = 1)
                    }
                    Text(s.description, style = HexaType.caption, color = c.inkFaint, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

/** Skill picker sheet body. */
@Composable
fun SkillsSheetContent(skills: List<Skill>, active: Skill?, onPick: (Skill?) -> Unit, onManage: () -> Unit) {
    val c = Hexa.colors
    Column(
        Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(start = 20.dp, end = 20.dp, bottom = 12.dp)
            .navigationBarsPadding()
    ) {
        Text("Skills", style = HexaType.sheetTitle, color = c.ink)
        Text(
            "A skill gives the model a playbook for one kind of task. It stays on for this chat until you turn it off. " +
                "Without one, the model picks a skill itself when your request clearly fits.",
            style = HexaType.small, color = c.inkMuted, modifier = Modifier.padding(top = 4.dp, bottom = 16.dp),
        )
        if (skills.isEmpty()) {
            Text("All skills are turned off. Turn some on in Manage skills.", style = HexaType.body, color = c.inkMuted)
        }
        skills.forEach { s ->
            val selected = s.id == active?.id
            Row(
                Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp)
                    .heightIn(min = 64.dp)
                    .clip(RoundedCornerShape(16.dp))
                    .background(if (selected) c.raised else Color.Transparent)
                    .border(1.dp, if (selected) c.inkFaint else c.line, RoundedCornerShape(16.dp))
                    .clickable(role = Role.RadioButton) { onPick(if (selected) null else s) }
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    Modifier.size(40.dp).clip(RoundedCornerShape(12.dp)).background(c.bg),
                    contentAlignment = Alignment.Center,
                ) { Icon(skillIcon(s.id), null, tint = c.ink, modifier = Modifier.size(22.dp)) }
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.Bottom) {
                        Text(s.title, style = HexaType.bodyStrong, color = c.ink)
                        Spacer(Modifier.width(8.dp))
                        Text("/${s.command}", style = HexaType.caption, color = c.inkFaint)
                    }
                    Text(s.description, style = HexaType.caption, color = c.inkMuted)
                }
                if (selected) {
                    Spacer(Modifier.width(8.dp))
                    Icon(Icons.Outlined.Check, "Selected", tint = c.ink)
                }
            }
        }
        Spacer(Modifier.height(8.dp))
        Row(
            Modifier
                .fillMaxWidth()
                .heightIn(min = 52.dp)
                .clip(RoundedCornerShape(12.dp))
                .clickable(onClick = onManage)
                .padding(horizontal = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("Manage skills", style = HexaType.body, color = c.ink, modifier = Modifier.weight(1f))
            Icon(Icons.AutoMirrored.Outlined.KeyboardArrowRight, null, tint = c.inkMuted)
        }
    }
}

/** Empty-chat shortcuts: one tap picks a skill and puts the cursor in the composer. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SkillStarters(skills: List<Skill>, onPick: (Skill) -> Unit, modifier: Modifier = Modifier) {
    val c = Hexa.colors
    if (skills.isEmpty()) return
    FlowRow(
        modifier,
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        skills.take(6).forEach { s ->
            Row(
                Modifier
                    .heightIn(min = 48.dp)
                    .clip(RoundedCornerShape(24.dp))
                    .border(1.dp, c.line, RoundedCornerShape(22.dp))
                    .clickable(role = Role.Button, onClickLabel = "Use ${s.title}") { onPick(s) }
                    .padding(horizontal = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Icon(skillIcon(s.id), null, tint = c.inkMuted, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text(s.title, style = HexaType.label, color = c.ink)
            }
        }
    }
}

/** The model's live checklist from update_plan. */
@Composable
fun PlanCard(steps: List<PlanStep>, live: Boolean) {
    val c = Hexa.colors
    val done = steps.count { it.state == StepState.Done }
    // While live, the first unfinished step is "current" even if the model didn't mark it.
    val current = if (!live) -1 else steps.indexOfFirst { it.state == StepState.Active }
        .takeIf { it >= 0 } ?: steps.indexOfFirst { it.state == StepState.Pending }
    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(c.surface)
            .border(1.dp, c.line, RoundedCornerShape(14.dp))
            .padding(horizontal = 14.dp, vertical = 12.dp)
            .semantics { contentDescription = "Plan, $done of ${steps.size} steps done" }
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Plan", style = HexaType.label, color = c.inkMuted, modifier = Modifier.weight(1f))
            Text("$done of ${steps.size}", style = HexaType.caption.copy(fontFeatureSettings = "tnum"), color = c.inkFaint)
        }
        Spacer(Modifier.height(6.dp))
        Box(Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(2.dp)).background(c.raised)) {
            Box(
                Modifier.fillMaxWidth(if (steps.isEmpty()) 0f else done.toFloat() / steps.size).height(3.dp)
                    .clip(RoundedCornerShape(2.dp)).background(c.stateWarm)
            )
        }
        Spacer(Modifier.height(8.dp))
        steps.forEachIndexed { i, s ->
            val isCurrent = i == current
            Row(Modifier.fillMaxWidth().padding(vertical = 5.dp), verticalAlignment = Alignment.Top) {
                StepMark(s.state, isCurrent)
                Spacer(Modifier.width(10.dp))
                Text(
                    s.text,
                    style = HexaType.small.copy(fontWeight = if (isCurrent) FontWeight.Medium else FontWeight.Normal),
                    color = when {
                        s.state == StepState.Done -> c.inkMuted
                        isCurrent -> c.ink
                        else -> c.inkMuted
                    },
                )
            }
        }
    }
}

@Composable
private fun StepMark(state: StepState, current: Boolean) {
    val c = Hexa.colors
    val box = Modifier.padding(top = 2.dp).size(16.dp)
    when {
        state == StepState.Done -> Box(box.clip(CircleShape).background(c.stateWarm), contentAlignment = Alignment.Center) {
            Icon(Icons.Outlined.Check, null, tint = c.bg, modifier = Modifier.size(12.dp))
        }
        current -> {
            val t = rememberInfiniteTransition(label = "step")
            val a by t.animateFloat(0.35f, 1f, infiniteRepeatable(tween(700, easing = LinearEasing), RepeatMode.Reverse), label = "stepPulse")
            Box(box.border(2.dp, c.stateWaking, CircleShape), contentAlignment = Alignment.Center) {
                Box(Modifier.size(6.dp).alpha(a).clip(CircleShape).background(c.stateWaking))
            }
        }
        else -> Box(box.border(1.5.dp, c.inkFaint, CircleShape))
    }
}
