package org.hexagonqwen4.hexa.ui.markdown

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.material.icons.outlined.FileDownload
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import org.hexagonqwen4.hexa.ui.common.TapTarget
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaColors
import org.hexagonqwen4.hexa.ui.theme.HexaType

/**
 * Renders Markdown as a column of blocks. While [streaming], only the trailing block changes per
 * update; finished blocks are equal data and skip recomposition and re-layout.
 */
@Composable
fun MarkdownText(text: String, streaming: Boolean, modifier: Modifier = Modifier) {
    val blocks = remember(text) { MarkdownParser.parse(text) }
    Column(modifier, verticalArrangement = Arrangement.spacedBy(12.dp)) {
        blocks.forEachIndexed { idx, b ->
            key(idx) { MdBlockView(b, streaming = streaming && idx == blocks.lastIndex) }
        }
    }
}

@Composable
private fun MdBlockView(block: MdBlock, streaming: Boolean) {
    val c = Hexa.colors
    when (block) {
        is MdBlock.Paragraph -> InlineText(block.text, HexaType.body, streaming)
        is MdBlock.Heading -> {
            val style = when (block.level) { 1 -> HexaType.h1; 2 -> HexaType.h2; else -> HexaType.h3 }
            InlineText(block.text, style, streaming, Modifier.padding(top = if (block.level <= 2) 6.dp else 2.dp))
        }
        is MdBlock.Code -> CodeBlock(block)
        is MdBlock.Quote -> Column(
            Modifier
                .fillMaxWidth()
                .drawBehind { drawRect(c.line, size = Size(3.dp.toPx(), size.height)) }
                .padding(start = 15.dp)
        ) {
            MarkdownText(block.text, streaming)
        }
        is MdBlock.ListBlock -> ListView(block, streaming)
        is MdBlock.Table -> TableView(block)
        MdBlock.Rule -> Box(Modifier.fillMaxWidth().padding(vertical = 4.dp).height(1.dp).background(c.line))
        is MdBlock.Math -> MathBlock(block.tex)
    }
}

@Composable
private fun InlineText(src: String, style: TextStyle, streaming: Boolean, modifier: Modifier = Modifier) {
    val c = Hexa.colors
    val annotated = remember(src, streaming, c) { buildInline(src, streaming, c) }
    Text(annotated, style = style, color = c.ink, modifier = modifier)
}

fun buildInline(src: String, streaming: Boolean, c: HexaColors): AnnotatedString {
    val spans = InlineParser.parse(src, streaming)
    val codeStyle = SpanStyle(fontFamily = FontFamily.Monospace, fontSize = 14.5.sp, background = c.raised)
    val linkStyles = TextLinkStyles(SpanStyle(color = c.link, textDecoration = TextDecoration.Underline))
    return buildAnnotatedString {
        fun emit(list: List<Inline>) {
            for (s in list) when (s) {
                is Inline.Plain -> append(s.text)
                is Inline.Code -> withStyle(codeStyle) { append("\u2009"); append(s.text); append("\u2009") }
                is Inline.Styled -> withStyle(
                    when (s.style) {
                        Inline.Style.Bold -> SpanStyle(fontWeight = FontWeight.SemiBold)
                        Inline.Style.Italic -> SpanStyle(fontStyle = FontStyle.Italic)
                        Inline.Style.Strike -> SpanStyle(textDecoration = TextDecoration.LineThrough)
                    }
                ) { emit(s.children) }
                is Inline.Math -> withStyle(SpanStyle(fontFamily = FontFamily.Serif)) { append(TexText.toUnicode(s.tex)) }
                is Inline.Link -> {
                    val url = s.url
                    if (url.startsWith("http://") || url.startsWith("https://") || url.startsWith("mailto:")) {
                        withLink(LinkAnnotation.Url(url, linkStyles)) { emit(s.children) }
                    } else emit(s.children)
                }
            }
        }
        emit(spans)
    }
}

@Composable
private fun ListView(block: MdBlock.ListBlock, streaming: Boolean) {
    val c = Hexa.colors
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        block.items.forEachIndexed { idx, item ->
            Row(Modifier.padding(start = (item.depth * 18).dp)) {
                val marker = when {
                    item.checked == true -> "☑"
                    item.checked == false -> "☐"
                    item.ordered -> "${item.number}."
                    item.depth == 0 -> "•"
                    else -> "◦"
                }
                Text(
                    marker,
                    style = HexaType.body,
                    color = if (item.ordered) c.inkMuted else c.inkFaint,
                    modifier = Modifier.widthIn(min = if (item.ordered) 24.dp else 16.dp),
                )
                Spacer(Modifier.width(6.dp))
                InlineText(item.text, HexaType.body, streaming && idx == block.items.lastIndex, Modifier.weight(1f))
            }
        }
    }
}

@Composable
private fun CodeBlock(block: MdBlock.Code) {
    val c = Hexa.colors
    val clipboard = LocalClipboardManager.current
    var copied by remember { mutableStateOf(false) }
    LaunchedEffect(copied) { if (copied) { delay(1500); copied = false } }
    val highlighted = remember(block.code, block.lang, c) { CodeHighlighter.highlight(block.code, block.lang, c) }
    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(c.codeBg)
            .border(1.dp, c.line, RoundedCornerShape(12.dp))
    ) {
        Row(
            Modifier.fillMaxWidth().padding(start = 14.dp, end = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                block.lang.ifEmpty { "code" },
                style = HexaType.caption,
                color = c.inkMuted,
                modifier = Modifier.weight(1f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            val preview = LocalHtmlPreview.current
            if (preview != null && block.closed && isPreviewable(block.lang)) {
                TapTarget(onClick = { preview(block.code, block.lang) }, contentDescription = "Preview this mockup") {
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 10.dp)) {
                        Icon(Icons.Outlined.Visibility, contentDescription = null, tint = c.ink, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Preview", style = HexaType.caption, color = c.ink)
                    }
                }
            }
            val saver = LocalCodeSaver.current
            if (saver != null && block.closed) {
                TapTarget(
                    onClick = { saver(CodeFiles.suggestName(block.lang, block.code), block.code) },
                    contentDescription = "Save as a file",
                ) {
                    Icon(Icons.Outlined.FileDownload, contentDescription = null, tint = c.inkMuted, modifier = Modifier.padding(horizontal = 12.dp).size(18.dp))
                }
            }
            TapTarget(
                onClick = { clipboard.setText(AnnotatedString(block.code)); copied = true },
                contentDescription = if (copied) "Copied" else "Copy code",
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 10.dp)) {
                    Icon(
                        if (copied) Icons.Outlined.Check else Icons.Outlined.ContentCopy,
                        contentDescription = null,
                        tint = c.inkMuted,
                        modifier = Modifier.size(18.dp),
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(if (copied) "Copied" else "Copy", style = HexaType.caption, color = c.inkMuted)
                }
            }
        }
        Box(Modifier.fillMaxWidth().height(1.dp).background(c.line))
        Box(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 14.dp, vertical = 12.dp)) {
            Text(highlighted, style = HexaType.code, color = c.ink, softWrap = false)
        }
    }
}

@Composable
private fun TableView(block: MdBlock.Table) {
    val c = Hexa.colors
    val cols = block.header.size
    Box(
        Modifier
            .clip(RoundedCornerShape(12.dp))
            .border(1.dp, c.line, RoundedCornerShape(12.dp))
            .horizontalScroll(rememberScrollState())
    ) {
        TableGrid(columns = cols, rowCount = block.rows.size + 1, divider = c.line, headerBg = c.raised, align = block.align) {
            block.header.forEach { h ->
                Box(Modifier.padding(horizontal = 12.dp, vertical = 9.dp)) {
                    InlineText(h, HexaType.small.copy(fontWeight = FontWeight.SemiBold), false)
                }
            }
            block.rows.forEach { r ->
                r.forEach { cell ->
                    Box(Modifier.padding(horizontal = 12.dp, vertical = 9.dp)) {
                        InlineText(cell, HexaType.small, false)
                    }
                }
            }
        }
    }
}

/** Grid layout: column width = widest cell (capped), row height = tallest cell, hairline dividers. */
@Composable
private fun TableGrid(
    columns: Int,
    rowCount: Int,
    divider: Color,
    headerBg: Color,
    align: List<Align>,
    content: @Composable () -> Unit,
) {
    val geo = remember { GridGeometry() }
    Layout(
        content = content,
        modifier = Modifier.drawBehind {
            val stroke = 1.dp.toPx()
            if (geo.heights.isNotEmpty()) drawRect(headerBg, size = Size(size.width, geo.heights[0].toFloat()))
            var y = 0f
            for (r in 0 until geo.heights.size - 1) {
                y += geo.heights[r]
                drawRect(divider, topLeft = Offset(0f, y), size = Size(size.width, stroke))
            }
            var x = 0f
            for (k in 0 until geo.widths.size - 1) {
                x += geo.widths[k]
                drawRect(divider, topLeft = Offset(x, 0f), size = Size(stroke, size.height))
            }
        },
    ) { measurables, constraints ->
        val maxCell = 280.dp.roundToPx()
        val cellConstraints = Constraints(maxWidth = maxCell)
        val placeables = measurables.map { it.measure(cellConstraints) }
        val widths = IntArray(columns)
        val heights = IntArray(rowCount)
        placeables.forEachIndexed { i, p ->
            val col = i % columns
            val row = i / columns
            if (row < rowCount) {
                widths[col] = maxOf(widths[col], p.width)
                heights[row] = maxOf(heights[row], p.height)
            }
        }
        val minTotal = constraints.minWidth
        if (widths.sum() < minTotal && columns > 0) {
            val extra = (minTotal - widths.sum()) / columns
            for (k in widths.indices) widths[k] += extra
        }
        geo.widths = widths
        geo.heights = heights
        layout(widths.sum(), heights.sum()) {
            var y = 0
            var idx = 0
            for (row in 0 until rowCount) {
                var x = 0
                for (col in 0 until columns) {
                    placeables.getOrNull(idx)?.let { p ->
                        val dx = when (align.getOrElse(col) { Align.Start }) {
                            Align.Start -> 0
                            Align.Center -> (widths[col] - p.width) / 2
                            Align.End -> widths[col] - p.width
                        }
                        p.placeRelative(x + dx, y)
                    }
                    x += widths[col]
                    idx++
                }
                y += heights[row]
            }
        }
    }
}

private class GridGeometry {
    var widths: IntArray = IntArray(0)
    var heights: IntArray = IntArray(0)
}

/** Display math, converted to Unicode and centred; long lines scroll sideways instead of wrapping. */
@Composable
private fun MathBlock(tex: String) {
    val c = Hexa.colors
    val text = remember(tex) { TexText.toUnicode(tex) }
    Box(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(c.surface),
        contentAlignment = Alignment.Center,
    ) {
        Box(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 12.dp)) {
        Text(
            text,
            style = HexaType.body.copy(fontFamily = FontFamily.Serif, fontSize = 18.sp, lineHeight = 28.sp),
            color = c.ink,
            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
            softWrap = false,
            modifier = Modifier.semantics { contentDescription = "Equation: $text" },
        )
        }
    }
}
