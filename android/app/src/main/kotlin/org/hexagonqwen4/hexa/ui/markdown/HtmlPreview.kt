package org.hexagonqwen4.hexa.ui.markdown

import android.annotation.SuppressLint
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import org.hexagonqwen4.hexa.ui.common.HexaIconButton
import org.hexagonqwen4.hexa.ui.common.Segmented
import org.hexagonqwen4.hexa.ui.theme.Hexa
import org.hexagonqwen4.hexa.ui.theme.HexaType

/** Provided by the chat screen; when set, html/svg code blocks get a Preview button. */
val LocalHtmlPreview = staticCompositionLocalOf<((String, String) -> Unit)?> { null }

fun isPreviewable(lang: String) = lang.lowercase() in setOf("html", "htm", "svg")

/** Full-screen, offline preview of a model-written mockup. No network, no file access, no navigation. */
@SuppressLint("SetJavaScriptEnabled")
@Composable
fun HtmlPreviewDialog(code: String, lang: String, onDismiss: () -> Unit) {
    val c = Hexa.colors
    var wide by remember { mutableStateOf(false) }
    val html = remember(code, lang) { wrapHtml(code, lang) }
    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false)) {
        Column(Modifier.fillMaxSize().background(c.bg).statusBarsPadding().navigationBarsPadding()) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                HexaIconButton(Icons.Outlined.Close, "Close preview", onDismiss)
                Text("Preview", style = HexaType.title, color = c.ink, modifier = Modifier.weight(1f))
                Segmented(listOf(false, true), wide, { if (it) "Desktop" else "Phone" }, { wide = it }, Modifier.widthIn(max = 200.dp).padding(end = 8.dp))
            }
            Box(Modifier.weight(1f).fillMaxWidth().background(androidx.compose.ui.graphics.Color.White)) {
                AndroidView(
                    factory = { ctx ->
                        WebView(ctx).apply {
                            settings.javaScriptEnabled = true
                            settings.blockNetworkLoads = true
                            settings.allowFileAccess = false
                            settings.allowContentAccess = false
                            settings.useWideViewPort = true
                            settings.loadWithOverviewMode = true
                            webViewClient = object : WebViewClient() {
                                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest) = true
                            }
                        }
                    },
                    update = { wv ->
                        wv.settings.useWideViewPort = wide
                        wv.settings.loadWithOverviewMode = wide
                        wv.loadDataWithBaseURL("about:blank", html, "text/html", "utf-8", null)
                    },
                    onRelease = { it.destroy() },
                    modifier = Modifier.fillMaxSize(),
                )
            }
        }
    }
}

private fun wrapHtml(code: String, lang: String): String {
    val t = code.trim()
    if (lang.lowercase() != "svg" && (t.startsWith("<!doctype", true) || t.startsWith("<html", true))) return t
    return "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">" +
        "<style>body{margin:0;font-family:system-ui,sans-serif}</style></head><body>$t</body></html>"
}
