# Hexa for Android (Jetpack Compose)

The chat app for HEXA-SRV. It talks to the engine only over `http://127.0.0.1:8765` (HTTP + SSE),
so the C/NPU side is untouched. Same package (`org.hexagonqwen4.hexa`), same signing key
(`android/debug.keystore`, alias `hexa`), same native payload, so `adb install -r` upgrades the
old app in place and keeps every chat and KV checkpoint.

## Build and install (Windows)

```powershell
# 1. Engine + skeleton as before (writes build\libhexa_engine.so and build\libqwen4_skel.so)
Set-Location "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25"; & .\scripts\build_all.ps1 -SkipSkel

# 2. APK (Gradle, release = R8 + non-debuggable, which is what makes scrolling and streaming smooth)
powershell -ExecutionPolicy Bypass -File "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\android\build_apk.ps1"

# 3. Install over the existing app (never uninstall: that would delete chats and checkpoints)
adb -s R5CY204B9GB install -r "c:\Users\Huang Yun Qi\Desktop\qwen4s25p\hexagon-qwen4-s25\android\build\Hexa.apk"
```

`build_apk.ps1` needs the Android SDK (`%LOCALAPPDATA%\Android\Sdk`, or pass `-SdkRoot`) with
platform **37.2** installed (Compose BOM 2026.12 requires it; Android Studio offers it, or run
`sdkmanager "platforms;android-37.2"`), and JDK 17+ (it picks up Android Studio's bundled JBR when
`JAVA_HOME` is unset). The first build downloads Gradle 9.9.4 and the dependencies.
`-Variant debug` builds a debuggable APK; expect visibly worse scrolling in debug builds.

Toolchain: AGP 9.5.3 (built-in Kotlin), Kotlin 2.4.21, Compose BOM 2026.12.00 (Material 3 1.5),
minSdk 31, targetSdk 36. No Room/OkHttp: chats stay in the existing `files/sessions.json` +
`files/chats/*.json` store, and streaming uses `HttpURLConnection`.

## What changed for you

| Before | Now |
|---|---|
| 16–18 dp icons in 36 dp targets | 24 dp icons, 48 dp touch targets everywhere |
| `EditText` sharing the UI thread with 13 Hz full-reply Markdown rebuilds | Compose text field isolated from the stream; the composer never recomposes per token |
| Every token re-rendered the whole reply and called `fullScroll()` | Snapshots at most every 50 ms; Markdown is parsed into blocks and only the last block changes |
| Auto-scroll fought you | Sticks to the bottom only while you're at the bottom. Drag up and it lets go at once; scroll back down or tap ↓ to re-attach |
| Status banner | Engine pill: gray off, amber loading, green warm (live tok/s while writing), blue when the laptop is using it |

### New in 2.1

Everything here is UI only: the engine, its HTTP contract and the C side are untouched.

- **Talk and listen.** The send button is a mic while the message box is empty: offline
  dictation through the phone's on-device recognizer (falls back to the default one if the
  on-device pack lacks your language). Every reply has **Read aloud** (offline TTS; code blocks
  and tables are announced, not spelled out). Send a message by voice and the reply is read back
  automatically, so a whole conversation can be hands-free (Settings › Replies to turn off).
- **Get things in.** + offers Photo (system photo picker), Camera (via `FileProvider`, no camera
  permission) or File. Paste a screenshot or insert an image from the keyboard and it becomes the
  attachment. **Share to Hexa** from any app (text, links, images, PDF, Word): it opens a new chat
  with the text in the composer and the file attached.
- **Get things out.** Share a reply, or long-press a chat in the drawer to **Share** it or
  **Export as Markdown** (with thinking, tools and plan in collapsible `<details>`). Code blocks
  have **Save**: the file name comes from the model's first-line comment (`# app.py`) or the
  language (`snippet.rs`). Tap a sent photo to view it full screen with pinch zoom.
- **Find and keep chats.** Search matches message text as well as titles ("In messages", with the
  match highlighted); tapping a hit opens the chat on that message and flashes it. **Pin** chats to
  the top. A pulsing dot marks the chat whose reply is still being written.
- **Long replies, pocket-friendly.** A notification when a reply finishes or a tool needs your OK
  while Hexa is in the background (tap to open that chat), a haptic tick when a reply lands and
  a nudge when approval is needed, unsent text saved per chat, and the model sheet shows battery
  and heat with advice when the phone is throttling.
- **Better replies to work with.** **Continue** on a stopped reply (the engine still holds what
  it wrote), **Retry, thinking deeply / without thinking** from the ⋯ menu, **Details** (prefill and
  decode speed, tokens, thinking and writing time). The speed line shortens to decode-only when it
  doesn't fit.
- **Math.** `$…$`, `\(…\)`, `$$…$$` and `\[…\]` render as readable Unicode (x², ½, √(b²−4ac),
  ∑ᵢ₌₁ⁿ, ℝ). Prices like "$5 and $10" and shell variables stay as written.
- **Comfort.** Chat text size (Small to Larger, messages only), a centred 760 dp column on
  tablets, foldables and landscape, launcher shortcuts (New chat, Speak, Research, Start model),
  and a one-time **What's new** sheet after updating (also in Settings).
- **Multi-chat clarity.** While a reply runs in another chat, the composer says where, with Open.
- **Speed in this chat.** The model sheet shows average writing and reading speed for the chat
  and a sparkline of each reply's writing speed (touch to read any point), next to the existing
  per-stage breakdown of the last reply.

### Screens

- **Chat.** Full-width Markdown replies (headings, lists, tables, quotes, syntax-highlighted code
  with Copy), right-aligned prompts. Thinking shows as a three-line live window that folds into
  "Thought for 4.2s" when the answer starts. Tool calls appear as rows you can expand; writes and
  non-read-only shell commands ask first, inline. Under the last reply: Copy, Read aloud, Regenerate, Edit, ⋯.
  Long-press a prompt for Copy / Edit.
- **Composer.** Attach (image or document), Thinking off / briefly / deeply (`think` +
  `max_thinking_tokens` 1024 for "briefly"), and a Send button that becomes Stop while generating.
  Ctrl+Enter sends from a hardware keyboard.
- **Model sheet** (tap the pill). Start model / Kill model, auto-kill when idle
  (1, 2, 5 min, screen off), context bar with Reset context, laptop link (USB / Wi-Fi / Bluetooth)
  and what to do when you send during a laptop request (wait or interrupt), plus the last reply's
  speed, draft acceptance, experts per token and a per-stage ms/token breakdown from `/v1/status`.
- **Drawer** (swipe or ☰). Chats grouped by day, search, rename / archive / delete on long-press,
  a chip icon on chats with a saved KV checkpoint (they resume without re-reading).
- **Settings.** 4-bit / 8-bit, MTP, loop mode (when `qwen4_loop.bin` exists), sampling, tools
  (web, files with All-files access, Shizuku shell), instructions and skills, theme (Obsidian dark
  by default, light, or follow system).
- **Outside the app.** The persistent notification shows the model state with a one-tap
  **Kill model** (or **Start model**) action, and there's a **Qwen4** Quick Settings tile.

### Skills and the agent harness

Five built-in skills ship in `app/src/main/assets/skills/` as Claude-style `SKILL.md` files:

| Skill | Command | What it does |
|---|---|---|
| Deep research | `/research` | Plans, runs 2-4 searches, reads the best 2-4 pages, writes a cited report. Offline it searches your files instead and says so. Up to 16 tool rounds. |
| Socratic tutor | `/tutor` | Diagnoses your level, then teaches by asking one question at a time with a 0-5 skill map (adapted from Jane Street's MIT-licensed skill). |
| Design | `/design` | Critiques or designs screens, flows and copy from the end user's side; can write an HTML mockup with a **Preview** button (offline WebView, network blocked). |
| Writing editor | `/edit` | Tightens drafts, emails and cover letters without changing your voice. |
| Offline travel kit | `/travel` | Itineraries, packing lists, phrasebooks, jet lag and time-zone maths, flagged where facts may be stale. |

How you use them:
- **Skills chip** in the composer, **`/command`** typed at the start of a message (suggestions appear as
  you type `/`), or the shortcuts on an empty chat. A picked skill stays on for that chat until you
  clear it.
- **Automatic**: with no skill picked, the model sees a one-line index of skills and calls
  `load_skill` when a request clearly fits. The chip then shows which skill it chose.

How the harness keeps this cheap at ~54 tok/s prefill:
- **Lazy loading.** The system prompt carries only `name: description` per skill (~25 tokens
  each). A playbook (600-700 tokens) is sent once, when first used, and tracked per chat so it
  is never re-sent while the engine still holds it (including across Regenerate/Edit rewinds and
  Reset context).
- **Plan + todo.** An `update_plan` tool lets the model post a checklist (`[x]` done, `[>]` in
  progress, `[ ]` pending). It renders as a live Plan card above the reply and is saved with it.
- **Round budgets.** Each skill can raise the tool-round cap for a turn (`max_rounds`), so deep
  research isn't cut off at the default 8.
- A `[Status]` line tells the model whether it is online and which tools work, so research and
  travel fall back cleanly on the plane.

Writing your own: **Settings → Instructions and skills → New skill** creates a file in
`Documents/Hexa/skills/` from this template (or tap a built-in and choose **Customize a copy**):

```markdown
---
name: meeting-notes            # id used by load_skill
description: Turns rough notes into decisions and action items.   # what the model sees in the index
command: notes                 # /notes
think: off                     # optional: off | low | high
max_rounds: 4                  # optional tool-round budget
mode: always                   # optional: keep it in the system prompt instead of loading on demand
---
# Meeting notes
Steps, rules and output format…
```

A file with the same `name` as a built-in replaces it. Plain Markdown files without a header still
work: the first heading becomes the title and the first sentence the description.

### How the engine controls map to HEXA-SRV

| UI | Endpoint |
|---|---|
| Start model | `POST /v1/state/load` with the current chat id (loads weights, restores that chat's checkpoint) |
| Kill model / auto-kill | `POST /v1/stop` if busy, then `POST /v1/unload` |
| Regenerate, Edit last prompt | `POST /v1/state/rewind` (turn 1 just resends with `reset:true`) |
| Reset context | `POST /v1/state/delete` + `POST /v1/reset`; the next message starts fresh with your instructions |
| Send while the laptop is busy | Wait: poll `/v1/status` until not busy. Interrupt: `POST /v1/stop` first |

Notes:
- The engine's own watchdog unloads the model after 5 minutes idle, so longer auto-kill options
  aren't offered.
- "Laptop" is detected as *the engine is busy and this app didn't start the request*. The link
  chips show which links are up (USB with adb, Wi-Fi, Bluetooth); Android doesn't expose which one
  the request came through, so the pill shows USB when adb is connected.
- Regenerate and Edit aren't offered for prompts with an image: the image isn't stored at full
  resolution, so it can't be resent.

## Code map

```
app/src/main/kotlin/org/hexagonqwen4/hexa/
  HexaApp.kt                 process singletons
  MainActivity.kt            edge-to-edge, theme, notification permission
  EngineTileService.kt       Quick Settings tile
  data/HexaHttp.kt           HTTP + SSE transport (black-box engine contract)
  data/Models.kt             EngineStatus, StreamEvent, ChatRequest, SSE parser
  data/Prefs.kt              preferences (same hexa_prefs keys as before)
  engine/EngineController.kt HexaBackendClient: observeStatus / startEngine / killEngine / streamChat / rewind
  engine/EngineNotifications.kt
  chat/ChatViewModel.kt      sessions, attachments, send / stop / regenerate / edit / continue, search, share-in
  chat/ChatText.kt           Markdown export, read-aloud text, search snippets (pure, unit-tested)
  chat/Speaker.kt            offline text-to-speech
  engine/ReplyNotifications.kt  reply-ready and needs-approval notifications
  chat/TurnRunner.kt         one turn: stream, tool rounds, approvals, plan + skill tools, 50 ms snapshots
  skills/Skills.kt           SKILL.md parser, plan checklist parser
  skills/Harness.kt          system prompt (skill index, planning, tool schemas), skill injection
  skills/SkillRegistry.kt    built-in (assets/skills) + workspace skills, enable/disable, customize
  ui/markdown/TexText.kt     LaTeX to Unicode for math
  ui/chat/VoiceInput.kt      offline dictation
  ui/...                     Compose screens (chat, markdown, engine, drawer, settings, workspace)
app/src/main/java/...        unchanged helpers: AgentTools, WebTools, FileTools, ShizukuBridge,
                             DocumentParser, ImageHelper, SessionStore, WorkspaceStore, EngineService
```

## Tests

```bash
./gradlew testDebugUnitTest            # Markdown, math, SSE protocol, HTTP client vs a fake engine, turn loop, skills, plans, export/speech/search
./gradlew updateDebugScreenshotTest    # renders the screens to app/src/screenshotTestDebug/reference
./gradlew validateDebugScreenshotTest  # compares against those renders
```
