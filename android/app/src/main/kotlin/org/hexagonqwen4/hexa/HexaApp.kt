package org.hexagonqwen4.hexa

import android.app.Application
import android.content.Context
import org.hexagonqwen4.hexa.data.HexaHttp
import org.hexagonqwen4.hexa.data.Prefs
import org.hexagonqwen4.hexa.engine.EngineController
import org.hexagonqwen4.hexa.skills.SkillRegistry

/** Process-wide singletons: one engine controller shared by the UI, the service, and the QS tile. */
class HexaApp : Application() {
    lateinit var prefs: Prefs
        private set
    lateinit var engine: EngineController
        private set
    lateinit var sessions: SessionStore
        private set
    lateinit var workspace: WorkspaceStore
        private set
    lateinit var skills: SkillRegistry
        private set

    override fun onCreate() {
        super.onCreate()
        prefs = Prefs(this)
        sessions = SessionStore(this)
        workspace = WorkspaceStore(this)
        skills = SkillRegistry(this, workspace)
        engine = EngineController(this, HexaHttp(), prefs)
    }

    companion object {
        @JvmStatic
        fun get(ctx: Context): HexaApp = ctx.applicationContext as HexaApp
    }
}
