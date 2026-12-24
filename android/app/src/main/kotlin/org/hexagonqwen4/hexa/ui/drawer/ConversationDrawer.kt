package org.hexagonqwen4.hexa.ui.drawer

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.input.TextFieldLineLimits
import androidx.compose.foundation.text.input.rememberTextFieldState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Archive
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.DriveFileRenameOutline
import androidx.compose.material.icons.outlined.EditNote
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Unarchive
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import org.hexagonqwen4.hexa.SessionStore
import org.hexagonqwen4.hexa.chat.SessionRow
import org.hexagonqwen4.hexa.ui.common.HexaIconButton
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType
import java.util.Calendar

@Composable
fun ConversationDrawer(
    sessions: List<SessionRow>,
    currentId: String,
    onSelect: (String) -> Unit,
    onNewChat: () -> Unit,
    onRename: (SessionRow) -> Unit,
    onArchive: (SessionRow, Boolean) -> Unit,
    onDelete: (SessionRow) -> Unit,
    onOpenSettings: () -> Unit,
    onOpenWorkspace: () -> Unit,
) {
    val c = Hexa.colors
    val query = rememberTextFieldState()
    var showArchived by remember { mutableStateOf(false) }
    val q = query.text.toString().trim().lowercase()
    val filtered = if (q.isEmpty()) sessions else sessions.filter { it.title.lowercase().contains(q) }
    val active = filtered.filter { !it.archived }
    val archived = filtered.filter { it.archived }
    val groups = remember(active) { groupByDay(active) }

    Column(
        Modifier
            .fillMaxHeight()
            .width(316.dp)
            .background(c.bg)
            .statusBarsPadding()
            .navigationBarsPadding()
    ) {
        Row(
            Modifier.fillMaxWidth().padding(start = 20.dp, end = 8.dp, top = 8.dp, bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("Chats", style = HexaType.sheetTitle, color = c.ink, modifier = Modifier.weight(1f))
            HexaIconButton(Icons.Outlined.EditNote, "New chat", onNewChat)
        }
        // Search
        Row(
            Modifier
                .padding(horizontal = 16.dp, vertical = 8.dp)
                .fillMaxWidth()
                .heightIn(min = 48.dp)
                .clip(RoundedCornerShape(24.dp))
                .background(c.surface)
                .border(1.dp, c.line, RoundedCornerShape(24.dp))
                .padding(horizontal = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(Icons.Outlined.Search, null, tint = c.inkMuted, modifier = Modifier.size(22.dp))
            Spacer(Modifier.width(10.dp))
            BasicTextField(
                state = query,
                modifier = Modifier.weight(1f).semantics { contentDescription = "Search chats" },
                textStyle = HexaType.body.copy(color = c.ink),
                cursorBrush = SolidColor(c.ink),
                lineLimits = TextFieldLineLimits.SingleLine,
                decorator = { inner ->
                    Box {
                        if (query.text.isEmpty()) Text("Search chats", style = HexaType.body, color = c.inkFaint)
                        inner()
                    }
                },
            )
        }

        LazyColumn(Modifier.weight(1f), contentPadding = PaddingValues(start = 8.dp, end = 8.dp, bottom = 12.dp)) {
            if (active.isEmpty() && archived.isEmpty()) {
                item {
                    Text(
                        if (q.isEmpty()) "Your chats will show up here." else "No chats match “$q”.",
                        style = HexaType.small, color = c.inkMuted,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 20.dp),
                    )
                }
            }
            groups.forEach { (label, rows) ->
                item(key = "h_$label") {
                    Text(label, style = HexaType.label, color = c.inkFaint, modifier = Modifier.padding(start = 12.dp, top = 16.dp, bottom = 4.dp))
                }
                items(rows, key = { it.id }) { row ->
                    SessionItem(row, row.id == currentId, onSelect, onRename, onArchive, onDelete, timeOnly = label == "Today" || label == "Yesterday")
                }
            }
            if (archived.isNotEmpty()) {
                item(key = "archived_header") {
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .padding(top = 12.dp)
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .clickable { showArchived = !showArchived }
                            .padding(horizontal = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("Archived · ${archived.size}", style = HexaType.label, color = c.inkMuted, modifier = Modifier.weight(1f))
                        Icon(Icons.Outlined.ExpandMore, null, tint = c.inkMuted, modifier = Modifier.rotate(if (showArchived) 180f else 0f))
                    }
                }
                if (showArchived) items(archived, key = { "a_" + it.id }) { row ->
                    SessionItem(row, row.id == currentId, onSelect, onRename, onArchive, onDelete)
                }
            }
        }

        Box(Modifier.fillMaxWidth().height(1.dp).background(c.line))
        DrawerFooterRow(Icons.Outlined.Description, "Instructions and skills", onOpenWorkspace)
        DrawerFooterRow(Icons.Outlined.Settings, "Settings", onOpenSettings)
    }
}

@Composable
private fun DrawerFooterRow(icon: androidx.compose.ui.graphics.vector.ImageVector, label: String, onClick: () -> Unit) {
    val c = Hexa.colors
    Row(
        Modifier
            .fillMaxWidth()
            .padding(horizontal = 8.dp)
            .heightIn(min = 52.dp)
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(icon, null, tint = c.inkMuted, modifier = Modifier.size(22.dp))
        Spacer(Modifier.width(14.dp))
        Text(label, style = HexaType.body, color = c.ink)
    }
}

@Composable
private fun SessionItem(
    row: SessionRow,
    selected: Boolean,
    onSelect: (String) -> Unit,
    onRename: (SessionRow) -> Unit,
    onArchive: (SessionRow, Boolean) -> Unit,
    onDelete: (SessionRow) -> Unit,
    timeOnly: Boolean = false,
) {
    val c = Hexa.colors
    val haptics = LocalHapticFeedback.current
    var menu by remember { mutableStateOf(false) }
    Box {
        Row(
            Modifier
                .fillMaxWidth()
                .heightIn(min = 52.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(if (selected) c.surface else androidx.compose.ui.graphics.Color.Transparent)
                .combinedClickable(
                    onClick = { onSelect(row.id) },
                    onLongClick = { haptics.performHapticFeedback(HapticFeedbackType.LongPress); menu = true },
                    onLongClickLabel = "Chat options",
                )
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                row.title,
                style = HexaType.body.copy(fontWeight = if (selected) FontWeight.Medium else FontWeight.Normal),
                color = if (row.archived) c.inkMuted else c.ink,
                maxLines = 1, overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            if (row.hasCheckpoint) {
                Spacer(Modifier.width(8.dp))
                Icon(
                    Icons.Outlined.Memory, "Saved context: resumes instantly",
                    tint = c.inkFaint, modifier = Modifier.size(16.dp),
                )
            }
            Spacer(Modifier.width(8.dp))
            Text(
                if (timeOnly) java.text.SimpleDateFormat("HH:mm", java.util.Locale.US).format(java.util.Date(row.updatedAt))
                else SessionStore.formatRelativeTime(row.updatedAt),
                style = HexaType.caption, color = c.inkFaint,
            )
        }
        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
            DropdownMenuItem(text = { Text("Rename") }, leadingIcon = { Icon(Icons.Outlined.DriveFileRenameOutline, null) },
                onClick = { menu = false; onRename(row) })
            DropdownMenuItem(
                text = { Text(if (row.archived) "Unarchive" else "Archive") },
                leadingIcon = { Icon(if (row.archived) Icons.Outlined.Unarchive else Icons.Outlined.Archive, null) },
                onClick = { menu = false; onArchive(row, !row.archived) },
            )
            DropdownMenuItem(
                text = { Text("Delete", color = c.danger) },
                leadingIcon = { Icon(Icons.Outlined.DeleteOutline, null, tint = c.danger) },
                onClick = { menu = false; onDelete(row) },
            )
        }
    }
}

private fun groupByDay(rows: List<SessionRow>): List<Pair<String, List<SessionRow>>> {
    if (rows.isEmpty()) return emptyList()
    val now = Calendar.getInstance()
    fun dayStart(offsetDays: Int): Long = (now.clone() as Calendar).apply {
        set(Calendar.HOUR_OF_DAY, 0); set(Calendar.MINUTE, 0); set(Calendar.SECOND, 0); set(Calendar.MILLISECOND, 0)
        add(Calendar.DAY_OF_YEAR, -offsetDays)
    }.timeInMillis
    val today = dayStart(0)
    val yesterday = dayStart(1)
    val week = dayStart(7)
    val buckets = linkedMapOf<String, MutableList<SessionRow>>()
    for (r in rows) {
        val label = when {
            r.updatedAt >= today -> "Today"
            r.updatedAt >= yesterday -> "Yesterday"
            r.updatedAt >= week -> "Previous 7 days"
            else -> "Older"
        }
        buckets.getOrPut(label) { ArrayList() }.add(r)
    }
    return buckets.map { it.key to it.value }
}
