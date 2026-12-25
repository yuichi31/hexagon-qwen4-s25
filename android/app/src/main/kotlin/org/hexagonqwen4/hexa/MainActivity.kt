package org.hexagonqwen4.hexa

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import org.hexagonqwen4.hexa.chat.ChatViewModel
import org.hexagonqwen4.hexa.data.ThemeMode
import org.hexagonqwen4.hexa.engine.ReplyNotifications
import org.hexagonqwen4.hexa.ui.chat.ChatScreen
import org.hexagonqwen4.hexa.ui.theme.HexaTheme

class MainActivity : ComponentActivity() {

    private val vm: ChatViewModel by viewModels()

    private val notifPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            val theme by vm.prefs.theme.collectAsStateWithLifecycle()
            val dark = when (theme) {
                ThemeMode.Dark -> true
                ThemeMode.Light -> false
                ThemeMode.System -> isSystemInDarkTheme()
            }
            DisposableEffect(dark) {
                val transparent = android.graphics.Color.TRANSPARENT
                enableEdgeToEdge(
                    statusBarStyle = if (dark) SystemBarStyle.dark(transparent) else SystemBarStyle.light(transparent, transparent),
                    navigationBarStyle = if (dark) SystemBarStyle.dark(transparent) else SystemBarStyle.light(transparent, transparent),
                )
                onDispose { }
            }
            HexaTheme(theme) { ChatScreen(vm) }
        }
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            notifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        // After the system recreates the activity it redelivers the launch intent; it was handled already.
        if (savedInstanceState == null) handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent?) {
        if (intent == null) return
        // Static launcher shortcuts carry their extras as strings.
        fun flag(name: String) = intent.getBooleanExtra(name, false) || intent.getStringExtra(name) == "true"
        if (flag(EXTRA_START_MODEL)) {
            intent.removeExtra(EXTRA_START_MODEL)
            vm.startModel()
        }
        when (intent.action) {
            ACTION_NEW_CHAT -> {
                vm.startFromShortcut(intent.getStringExtra(EXTRA_SKILL), flag(EXTRA_VOICE))
                intent.action = Intent.ACTION_MAIN
            }
            Intent.ACTION_SEND -> {
                @Suppress("DEPRECATION")
                val stream = if (android.os.Build.VERSION.SDK_INT >= 33)
                    intent.getParcelableExtra(Intent.EXTRA_STREAM, android.net.Uri::class.java)
                else intent.getParcelableExtra(Intent.EXTRA_STREAM) as? android.net.Uri
                vm.receiveShare(
                    intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString(),
                    intent.getStringExtra(Intent.EXTRA_SUBJECT),
                    stream,
                )
                intent.action = Intent.ACTION_MAIN // don't re-import on rotation or recreate
            }
        }
        intent.getStringExtra(EXTRA_SESSION)?.let { sid ->
            intent.removeExtra(EXTRA_SESSION)
            vm.selectSession(sid)
            ReplyNotifications.clear(this, sid)
        }
    }

    override fun onStart() {
        super.onStart()
        HexaApp.get(this).engine.uiVisible = true
        HexaApp.get(this).engine.startService()
    }

    override fun onStop() {
        HexaApp.get(this).engine.uiVisible = false
        super.onStop()
    }

    companion object {
        const val EXTRA_START_MODEL = "start_model"
        const val EXTRA_SESSION = "session_id"
        const val ACTION_NEW_CHAT = "org.hexagonqwen4.hexa.NEW_CHAT"
        const val EXTRA_SKILL = "skill"
        const val EXTRA_VOICE = "voice"
    }
}
