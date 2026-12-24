package org.hexagonqwen4.hexa.ui.workspace

import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.input.TextFieldLineLimits
import androidx.compose.foundation.text.input.TextFieldState
import androidx.compose.foundation.text.input.rememberTextFieldState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.LifecycleResumeEffect
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.FlowPreview
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.hexagonqwen4.hexa.WorkspaceStore
import org.hexagonqwen4.hexa.ui.common.HexaIconButton
import org.hexagonqwen4.hexa.ui.common.PrimaryButton
import org.hexagonqwen4.hexa.ui.common.SectionLabel
import org.hexagonqwen4.hexa.ui.common.SwitchRow
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType

/** Custom instructions (system.md) and skill files (skills folder), applied when a chat starts. */
@Composable
fun WorkspaceScreen(workspace: WorkspaceStore, onBack: () -> Unit) {
    var editing by remember { mutableStateOf<String?>(null) }
    val e = editing
    // Full-screen layer: swallow touches so nothing underneath reacts.
    Box(Modifier.fillMaxSize().pointerInput(Unit) { awaitPointerEventScope { while (true) awaitPointerEvent() } }) {
        if (e != null) {
            SkillEditor(workspace, e, onBack = { editing = null })
        } else {
            WorkspaceHome(workspace, onBack, onEdit = { editing = it })
        }
    }
}

@OptIn(FlowPreview::class)
@Composable
private fun WorkspaceHome(workspace: WorkspaceStore, onBack: () -> Unit, onEdit: (String) -> Unit) {
    val c = Hexa.colors
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    BackHandler(onBack = onBack)

    var refresh by remember { mutableIntStateOf(0) }
    LifecycleResumeEffect(Unit) { workspace.ensureStructure(); refresh++; onPauseOrDispose { } }
    val sysState = rememberTextFieldState()
    var loaded by remember { mutableStateOf(false) }
    var sysOn by remember { mutableStateOf(workspace.isSystemEnabled()) }
    var saved by remember { mutableStateOf(false) }
    var newSkill by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        val text = withContext(Dispatchers.IO) { workspace.readSystemPrompt() }
        sysState.edit { replace(0, length, text) }
        loaded = true
        snapshotFlow { sysState.text.toString() }.drop(1).debounce(600).collect { t ->
            withContext(Dispatchers.IO) { workspace.writeSystemPrompt(t) }
            saved = true
        }
    }
    val skills = remember(refresh) { workspace.listSkills() }
    val external = remember(refresh) { workspace.hasExternalAccess() }

    Column(
        Modifier.fillMaxSize().background(c.bg).statusBarsPadding().navigationBarsPadding().imePadding()
    ) {
        TopRow("Instructions and skills", onBack)
        Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 20.dp)) {
            Text(
                "These are added to the start of every new chat. Existing chats keep what they started with.",
                style = HexaType.small, color = c.inkMuted,
            )
            if (!external) {
                Spacer(Modifier.height(16.dp))
                Column(
                    Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(c.surface)
                        .border(1.dp, c.line, RoundedCornerShape(16.dp)).padding(16.dp)
                ) {
                    Text("Stored inside the app", style = HexaType.bodyStrong, color = c.ink)
                    Spacer(Modifier.height(4.dp))
                    Text(
                        "Allow All files access to keep these in Documents/Hexa, where you can edit them from a computer.",
                        style = HexaType.small, color = c.inkMuted,
                    )
                    Spacer(Modifier.height(12.dp))
                    PrimaryButton("Allow access", onClick = {
                        val i = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:${ctx.packageName}"))
                        runCatching { ctx.startActivity(i) }
                    })
                }
            }

            Spacer(Modifier.height(24.dp))
            SectionLabel("Custom instructions")
            SwitchRow("Use custom instructions", sysOn, { sysOn = it; workspace.setSystemEnabled(it) })
            Spacer(Modifier.height(8.dp))
            EditorBox(sysState, placeholder = "For example: Answer concisely. Use metric units.", minHeight = 160, enabled = loaded)
            Text(
                if (saved) "Saved" else "Saves as you type",
                style = HexaType.caption, color = c.inkFaint, modifier = Modifier.padding(top = 6.dp, start = 4.dp),
            )

            Spacer(Modifier.height(24.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                SectionLabel("Skills", Modifier.weight(1f))
                Row(
                    Modifier.clip(RoundedCornerShape(12.dp)).clickable { newSkill = true }.padding(horizontal = 10.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(Icons.Outlined.Add, null, tint = c.ink, modifier = Modifier.size(20.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("New skill", style = HexaType.label, color = c.ink)
                }
            }
            if (skills.isEmpty()) {
                Text(
                    "Skills are reusable instruction files. Turn one on and it joins every new chat.",
                    style = HexaType.small, color = c.inkMuted, modifier = Modifier.padding(vertical = 8.dp),
                )
            }
            skills.forEach { s ->
                Row(
                    Modifier
                        .fillMaxWidth()
                        .heightIn(min = 60.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .clickable { onEdit(s.fileName) }
                        .padding(horizontal = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f)) {
                        Text(s.title, style = HexaType.body, color = c.ink)
                        Text(s.fileName, style = HexaType.caption, color = c.inkFaint)
                    }
                    var on by remember(s.fileName, refresh) { mutableStateOf(s.enabled) }
                    Switch(
                        checked = on,
                        onCheckedChange = { on = it; workspace.setSkillEnabled(s.fileName, it) },
                        colors = SwitchDefaults.colors(
                            checkedThumbColor = c.bg, checkedTrackColor = c.stateWarm, checkedBorderColor = c.stateWarm,
                            uncheckedThumbColor = c.inkMuted, uncheckedTrackColor = c.raised, uncheckedBorderColor = c.line,
                        ),
                    )
                }
            }
            Spacer(Modifier.height(32.dp))
        }
    }

    if (newSkill) {
        val name = rememberTextFieldState()
        AlertDialog(
            onDismissRequest = { newSkill = false },
            title = { Text("New skill") },
            text = { EditorBox(name, placeholder = "Name, e.g. Trip planner", minHeight = 0, singleLine = true) },
            confirmButton = {
                TextButton(onClick = {
                    val n = name.text.toString().trim()
                    if (n.isNotEmpty()) {
                        scope.launch {
                            val item = withContext(Dispatchers.IO) { workspace.createSkill(n, "# $n\n\n") }
                            newSkill = false
                            refresh++
                            onEdit(item.fileName)
                        }
                    }
                }) { Text("Create") }
            },
            dismissButton = { TextButton(onClick = { newSkill = false }) { Text("Cancel") } },
        )
    }
}

@OptIn(FlowPreview::class)
@Composable
private fun SkillEditor(workspace: WorkspaceStore, fileName: String, onBack: () -> Unit) {
    val c = Hexa.colors
    val state = rememberTextFieldState()
    var loaded by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val save: () -> Unit = {
        if (loaded) {
            val t = state.text.toString()
            scope.launch(Dispatchers.IO) { workspace.writeSkill(fileName, t) }
        }
    }
    BackHandler { save(); onBack() }
    LaunchedEffect(fileName) {
        val text = withContext(Dispatchers.IO) { workspace.readSkill(fileName) }
        state.edit { replace(0, length, text) }
        loaded = true
        snapshotFlow { state.text.toString() }.drop(1).debounce(600).collect { t ->
            withContext(Dispatchers.IO) { workspace.writeSkill(fileName, t) }
        }
    }
    Column(Modifier.fillMaxSize().background(c.bg).statusBarsPadding().navigationBarsPadding().imePadding()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            HexaIconButton(Icons.AutoMirrored.Outlined.ArrowBack, "Back", { save(); onBack() })
            Text(fileName, style = HexaType.title, color = c.ink, modifier = Modifier.weight(1f))
            HexaIconButton(Icons.Outlined.DeleteOutline, "Delete skill", { confirmDelete = true }, tint = c.danger)
        }
        Box(Modifier.weight(1f).fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)) {
            EditorBox(state, placeholder = "Write the skill in Markdown.", minHeight = 0, fill = true, enabled = loaded)
        }
    }
    if (confirmDelete) {
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            title = { Text("Delete this skill?") },
            text = { Text("$fileName will be removed from the skills folder.") },
            confirmButton = {
                TextButton(onClick = {
                    confirmDelete = false
                    scope.launch {
                        withContext(Dispatchers.IO) { workspace.deleteSkill(fileName) }
                        onBack()
                    }
                }) { Text("Delete", color = c.danger) }
            },
            dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun TopRow(title: String, onBack: () -> Unit) {
    val c = Hexa.colors
    Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        HexaIconButton(Icons.AutoMirrored.Outlined.ArrowBack, "Back", onBack)
        Text(title, style = HexaType.title, color = c.ink)
    }
}

@Composable
private fun EditorBox(
    state: TextFieldState,
    placeholder: String,
    minHeight: Int,
    singleLine: Boolean = false,
    fill: Boolean = false,
    enabled: Boolean = true,
) {
    val c = Hexa.colors
    BasicTextField(
        state = state,
        enabled = enabled,
        modifier = Modifier
            .fillMaxWidth()
            .then(if (fill) Modifier.fillMaxSize() else Modifier.heightIn(min = minHeight.dp))
            .clip(RoundedCornerShape(16.dp))
            .background(c.surface)
            .border(1.dp, c.line, RoundedCornerShape(16.dp))
            .padding(16.dp)
            .semantics { contentDescription = placeholder },
        textStyle = HexaType.body.copy(color = c.ink),
        cursorBrush = SolidColor(c.ink),
        lineLimits = if (singleLine) TextFieldLineLimits.SingleLine else TextFieldLineLimits.MultiLine(),
        decorator = { inner ->
            Box {
                if (state.text.isEmpty()) Text(placeholder, style = HexaType.body, color = c.inkFaint)
                inner()
            }
        },
    )
}
