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
import org.hexagonqwen4.hexa.chat.ChatText
import androidx.compose.material.icons.outlined.FileDownload
import androidx.compose.material.icons.outlined.PushPin
import androidx.compose.material.icons.outlined.Share
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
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
    onPin: (SessionRow, Boolean) -> Unit = { _, _ -> },
    onShare: (SessionRow) -> Unit = {},
    onExport: (SessionRow) -> Unit = {},
    searchHits: List<ChatText.Hit> = emptyList(),
    onQuery: (String) -> Unit = {},
    initialQuery: String = "",
    onOpenHit: (ChatText.Hit, String) -> Unit = { h, _ -> onSelect(h.sessionId) },
    replyingId: String? = null,
) {
    val c = Hexa.colors
    val query = rememberTextFieldState(initialQuery)
    var showArchived by remember { mutableStateOf(false) }
    val q = query.text.toString().trim().lowercase()
    LaunchedEffect(q) { onQuery(q) }
    val filtered = if (q.isEmpty()) sessions else sessions.filter { it.title.lowercase().contains(q) }
    val active = filtered.filter { !it.archived }
    val archived = filtered.filter { it.archived }
    val pinned = active.filter { it.pinned }
    val groups = remember(active) { groupByDay(active.filter { !it.pinned }) }
    // Chats whose messages (not titles) match: shown under their own heading with a snippet.
    val byId = remember(sessions) { sessions.associateBy { it.id } }
    val titleIds = filtered.mapTo(HashSet()) { it.id }
    val messageHits = if (q.length < 2) emptyList() else searchHits.filter { it.sessionId !in titleIds && byId.containsKey(it.sessionId) }
    val menu = RowMenu(onRename, onArchive, onDelete, onPin, onShare, onExport, replyingId)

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
            if (active.isEmpty() && archived.isEmpty() && messageHits.isEmpty()) {
                item {
                    Text(
                        if (q.isEmpty()) "Your chats will show up here." else "No chats mention “$q”.",
                        style = HexaType.small, color = c.inkMuted,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 20.dp),
                    )
                }
            }
            if (pinned.isNotEmpty()) {
                item(key = "h_pinned") { GroupLabel("Pinned") }
                items(pinned, key = { "p_" + it.id }) { row -> SessionItem(row, row.id == currentId, onSelect, menu) }
            }
            groups.forEach { (label, rows) ->
                item(key = "h_$label") { GroupLabel(label) }
                items(rows, key = { it.id }) { row ->
                    SessionItem(row, row.id == currentId, onSelect, menu, timeOnly = label == "Today" || label == "Yesterday")
                }
            }
            if (messageHits.isNotEmpty()) {
                item(key = "h_messages") { GroupLabel("In messages") }
                items(messageHits, key = { "m_" + it.sessionId }) { hit -> HitItem(hit, hit.sessionId == currentId) { onOpenHit(hit, q) } }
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
                if (showArchived || q.isNotEmpty()) items(archived, key = { "a_" + it.id }) { row ->
                    SessionItem(row, row.id == currentId, onSelect, menu)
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
private fun GroupLabel(label: String) {
    Text(label, style = HexaType.label, color = Hexa.colors.inkFaint, modifier = Modifier.padding(start = 12.dp, top = 16.dp, bottom = 4.dp))
}

/** The long-press menu's actions, bundled so rows stay cheap to pass around. */
private class RowMenu(
    val onRename: (SessionRow) -> Unit,
    val onArchive: (SessionRow, Boolean) -> Unit,
    val onDelete: (SessionRow) -> Unit,
    val onPin: (SessionRow, Boolean) -> Unit,
    val onShare: (SessionRow) -> Unit,
    val onExport: (SessionRow) -> Unit,
    val replyingId: String?,
)

@Composable
private fun HitItem(hit: ChatText.Hit, selected: Boolean, onOpen: () -> Unit) {
    val c = Hexa.colors
    val snippet = remember(hit) {
        buildAnnotatedString {
            append(hit.snippet)
            val end = (hit.matchStart + hit.matchLength).coerceAtMost(hit.snippet.length)
            if (hit.matchStart in 0 until end) {
                addStyle(SpanStyle(color = c.ink, fontWeight = FontWeight.SemiBold, background = c.raised), hit.matchStart, end)
            }
        }
    }
    Column(
        Modifier
            .fillMaxWidth()
            .heightIn(min = 52.dp)
            .clip(RoundedCornerShape(12.dp))
            .background(if (selected) c.surface else androidx.compose.ui.graphics.Color.Transparent)
            .clickable(onClick = onOpen)
            .padding(horizontal = 12.dp, vertical = 10.dp),
    ) {
        Text(hit.title, style = HexaType.body, color = c.ink, maxLines = 1, overflow = TextOverflow.Ellipsis)
        Spacer(Modifier.height(2.dp))
        Text(snippet, style = HexaType.small, color = c.inkMuted, maxLines = 2, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun SessionItem(
    row: SessionRow,
    selected: Boolean,
    onSelect: (String) -> Unit,
    menuActions: RowMenu,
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
            if (row.pinned) {
                Spacer(Modifier.width(8.dp))
                Icon(Icons.Outlined.PushPin, "Pinned", tint = c.inkFaint, modifier = Modifier.size(16.dp))
            }
            if (row.hasCheckpoint) {
                Spacer(Modifier.width(8.dp))
                Icon(
                    Icons.Outlined.Memory, "Saved context: resumes instantly",
                    tint = c.inkFaint, modifier = Modifier.size(16.dp),
                )
            }
            Spacer(Modifier.width(8.dp))
            if (row.id == menuActions.replyingId) {
                ReplyingDot()
            } else Text(
                if (timeOnly) java.text.SimpleDateFormat("HH:mm", java.util.Locale.US).format(java.util.Date(row.updatedAt))
                else SessionStore.formatRelativeTime(row.updatedAt),
                style = HexaType.caption, color = c.inkFaint,
            )
        }
        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
            if (!row.archived) DropdownMenuItem(
                text = { Text(if (row.pinned) "Unpin" else "Pin to top") },
                leadingIcon = { Icon(Icons.Outlined.PushPin, null) },
                onClick = { menu = false; menuActions.onPin(row, !row.pinned) },
            )
            DropdownMenuItem(text = { Text("Rename") }, leadingIcon = { Icon(Icons.Outlined.DriveFileRenameOutline, null) },
                onClick = { menu = false; menuActions.onRename(row) })
            DropdownMenuItem(text = { Text("Share") }, leadingIcon = { Icon(Icons.Outlined.Share, null) },
                onClick = { menu = false; menuActions.onShare(row) })
            DropdownMenuItem(text = { Text("Export as Markdown") }, leadingIcon = { Icon(Icons.Outlined.FileDownload, null) },
                onClick = { menu = false; menuActions.onExport(row) })
            DropdownMenuItem(
                text = { Text(if (row.archived) "Unarchive" else "Archive") },
                leadingIcon = { Icon(if (row.archived) Icons.Outlined.Unarchive else Icons.Outlined.Archive, null) },
                onClick = { menu = false; menuActions.onArchive(row, !row.archived) },
            )
            DropdownMenuItem(
                text = { Text("Delete", color = c.danger) },
                leadingIcon = { Icon(Icons.Outlined.DeleteOutline, null, tint = c.danger) },
                onClick = { menu = false; menuActions.onDelete(row) },
            )
        }
    }
}

/** A softly pulsing dot where the time would be: this chat's reply is still being written. */
@Composable
private fun ReplyingDot() {
    val c = Hexa.colors
    val t = rememberInfiniteTransition(label = "replying")
    val a by t.animateFloat(0.35f, 1f, infiniteRepeatable(tween(700), RepeatMode.Reverse), label = "replyingAlpha")
    Box(
        Modifier
            .semantics { contentDescription = "Replying" }
            .size(10.dp)
            .graphicsLayer { alpha = a }
            .clip(androidx.compose.foundation.shape.CircleShape)
            .background(c.stateWarm)
    )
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
