# AGENTS.md

Shared guidance for every coding agent working in this repository (Claude Code, Google Antigravity, and others). `CLAUDE.md` imports this file, and Antigravity reads it directly. **Edit the rules here, not in `CLAUDE.md`.**

## Project status

VoiceTrans VI: an offline Android app that captures English or Mandarin speech **playing on the phone** (videos), transcribes it, and translates it (Vietnamese by default). **Implementation is in progress**: track it on `.coord/board.md` and in the plan `docs/superpowers/plans/2026-11-07-voicetrans-android17-mvp.md`. `README.md` is the original spec (Vietnamese); where it conflicts with the decisions below or the plan, the decisions and the plan win. Still open: app name/package (placeholders `VoiceTrans VI` / `io.github.thanhngochoang.voicetrans`).

## Settled decisions (do not revisit)

- Target devices are Samsung phones with Google Play Services. **Translation is offline NMT in the shared Rust core** (`rust/crates/voicetrans-core`): VietAI envit5-translation (T5, int8) for English, HachimiMT zh-vi (Marian, int8) for Chinese, into Vietnamese only. **Speech recognition is SenseVoice int8 (sherpa-onnx offline recognizer) behind Silero VAD and the core's shared segmenter**, on Android and the desktop alike. Model set chosen by measurement on 2026-12-24 at the user's request (lightest, fastest, best quality; see `docs/superpowers/specs/2026-12-24-unified-models.md`); it replaces NLLB-600M + OPUS-MT zh-vi (user decisions 2026-11-30 and 2026-12-01) and the streaming Zipformer, and supersedes the earlier ML Kit decision.
- The app is distributed as a local APK (adb or sideload), not through Google Play. **Models are not bundled in the APK** (changed 2026-11-21 at the user's request, replacing the earlier "bundled in assets" decision): the app downloads them on first run, see Models below.
- Build only for `arm64-v8a`.
- Additions beyond the README (decided 2026-11-07):
  - The **translation target is Vietnamese only**. The source mode is Auto / EN / ZH with default ZH (the ASR model supports only EN and ZH).
  - The **UI language is switchable between Vietnamese and English** through per-app locales. All strings go in `res/values` (vi, default) and `res/values-en`.
  - **The audio source is sound playing on the phone (AudioPlaybackCapture via MediaProjection), not the microphone.** This replaces the README's `AudioRecord`/`VOICE_RECOGNITION` mic design. It needs `RECORD_AUDIO`, a fresh screen-capture consent each session, and a `mediaProjection` FGS that calls `startForeground` before `getMediaProjection`. Calls and DRM apps can't be captured.
  - The theme is **dark-first** with one accent color. The UI source of truth is `docs/design/ui-spec.md`, and the implementation plan is `docs/superpowers/plans/2026-11-07-voicetrans-android17-mvp.md` (target device: Android 17 / One UI 8.5).

### UI & Floating Subtitle Rules (All Platforms: Android, macOS, Windows)
- **SaaS Product UI Standard:** All main app, settings, and control windows must follow a clean, modern dark-first SaaS product design (slate/charcoal card surfaces, crisp 1px borders, restrained single primary accent `#0166F6` / `#7CB0FF`, clear visual hierarchy, segmented selectors, status pills, and no raw emoji clutter).
- **Pure Float Sub (Zero Buttons Rule):** The floating subtitle overlay ("float sub") on **every platform** (Android, macOS, Windows) **must NOT contain any buttons or interactive toolbars** (no hover bar, lock, mode, font size, close, exit, settings, or monitor buttons). It renders only subtitle text, language badges, live partial text, and status/music notices.
- **Press-and-Hold Move in Any Mode:** Pressing and holding on the float sub must allow moving/repositioning it regardless of mode (including locked/click-through mode).
- **Where Controls Live:** All controls (Start/Stop, Lock/Unlock, Show/Hide Float Sub, Display Mode, Line Order, Font Size, Opacity, Multi-Monitor switching, Quit) belong exclusively in the Main App Window / Settings / Menu Bar / System Tray / Notification.
- **Windows Desktop Architecture:** Enforce single-instance (1 PID), keep the Main Settings Window separate from the Float Sub, allow minimizing the Settings window to the System Tray while leaving the Float Sub visible, and embed the app icon into the executable and windows (Task Manager, Taskbar, Tray, Desktop shortcut).

## Build environment

- SDK path: `local.properties` → `sdk.dir=/Users/macbook/Documents/Projects/MINE/photo-booking/booking/.android-sdk` (gitignored). `$ANDROID_HOME` in `~/.zshrc` points to a moved folder, and `local.properties` wins.
- Toolchain: **Azul Zulu JDK 21 LTS arm64** (auto-provisioned by Gradle into `~/.gradle/jdks` via `gradle/gradle-daemon-jvm.properties`; refresh after each quarterly Java security release with `./gradlew updateDaemonJvm --jvm-version=21 --jvm-vendor=azul`), Gradle 9.6.0 (wrapper), AGP 9.5.0, build-tools 36.0.0, NDK 28.2.13676358, platform `android-37.0`. Bytecode target is 17. Run Gradle with `export JAVA_HOME=~/.gradle/jdks/azul_systems__inc_-21-aarch64-os_x.2/zulu21.54.107-ca-jdk21.0.13-macosx_aarch64/Contents/Home`. Rust: stable via rustup (Homebrew `rustup`; put `/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin` on PATH), target `aarch64-linux-android`, `cargo-ndk`; the Cargo workspace is `rust/`. Don't use the old Oracle 17.0.2 (unpatched, x86_64) or Homebrew openjdk 23 (EOL).
- The host is an **Apple M1 (arm64)**. Instrumented tests run on the physical phone or an arm64 emulator. Only an API 35 arm64 image is installed.
- **`connectedDebugAndroidTest` uninstalls the app and the test APK when it finishes**, which wipes app data, including the models downloaded into `filesDir/models`. Tests get the models through `TestModels.dir()`, which downloads them in the same run, and an offline (airplane-mode) check must go: `./gradlew :app:installDebug :app:installDebugAndroidTest`, an online `adb shell am instrument -w -e class <Test> io.github.thanhngochoang.voicetrans.test/androidx.test.runner.AndroidJUnitRunner` to download the models, `adb shell cmd connectivity airplane-mode enable`, then `am instrument` again for the offline tests. Always `airplane-mode disable` afterwards and release the device lock.
- The Bash tool has no `timeout` command; use background runs with a monitor instead.

## Git and multiple agents (mandatory)

Two agents may work on this repo **at the same time**, for example Claude Code and Google Antigravity. They must never share a working directory, and **nothing reaches GitHub unless the user asks for it.**

### Pushing to GitHub
- **Never `git push`, open a PR, or merge into `main` unless the user explicitly asks in the current conversation.** An earlier "commit lên" or "push" covers that one time only, not later work.
- Commit **locally** on your own branch. The plan's per-task "Commit" steps mean a local commit. Batch the work; don't push after every task.
- Never force-push, never rewrite commits that are already on `origin`, and **workers** never commit on `main`. On `main` only the coordinator commits, and only merges plus docs/coordination changes (AGENTS.md, plan, spec, scripts).

### Isolation: one worktree and one branch per agent
- Each agent works in its own git worktree inside the project, so the sandbox can write to it:
  `git worktree add .worktrees/<lane> -b agent/<lane>` (`.worktrees/` is gitignored). If an agent has built-in worktree isolation (Claude Code), that works too, as long as the worktree is not shared.
- **Antigravity:** open the worktree folder (for example `.worktrees/lane-b`) as the Antigravity workspace, **never the repo root** while another agent works there. Antigravity reads this `AGENTS.md` from the worktree. In Antigravity's terminal settings, keep `git push` (and `git push --force`, `gh pr create`) **out of** the auto-run allow list, or add them to the deny list, so a push always needs a human click.
- `local.properties` is gitignored, so **copy it into each new worktree**, or Gradle can't find the SDK.
- Only touch your own worktree and branch. Never check out, rebase, reset, commit to or delete the other agent's branch or worktree.

### Roles
- **Coordinator: one Claude Code session in the repo root** (the main worktree, on `main`). It:
  - assigns plan tasks to lanes on the board and keeps the board's dependencies and statuses true;
  - reviews each task a worker marks `review`: reads the diff against the plan's Interfaces block, runs that task's tests in the lane worktree, then sets `done` or sends it back with notes;
  - **merges lane branches into the local `main`** at the sync points (below), only after the full JVM test suite passes on the merged result, and then tells the lanes to rebase;
  - decides `INTERFACE CHANGE` requests. It asks the user when a change alters the plan or the UI spec;
  - **never pushes** unless the user asks, and never writes feature code in the root. Feature code is written only in lane worktrees.
- **Workers: one per lane, each in its own worktree.**
  - **Lane A:** Claude Code (a second session, or a subagent the coordinator starts with worktree isolation) in `.worktrees/lane-a`.
  - **Lane B:** Google Antigravity with `.worktrees/lane-b` opened as its workspace.
  - Workers only take tasks the board assigns to their lane, in order. They never edit another lane's rows or decide merges.

### The board: `.coord/board.md`
- It lives in the **main repo root**, in `.coord/`, which is gitignored and never committed. It is outside `.git/` because Claude Code's sandbox blocks writes there. From any worktree, find it with:
  `COORD="$(git rev-parse --path-format=absolute --git-common-dir)/../.coord"`
- Only the coordinator adds rows, changes the `Lane` column, or sets `done`. Workers move their own rows `assigned → in-progress → review` (or `blocked`) and fill `Notes`.
- **Worker loop:**
  1. Read the board.
  2. Take the first row assigned to your lane whose `Deps` are all `done` **or are your own lane's rows in `review`** (don't wait idle for the coordinator's review; it runs in parallel and sends `FIX` if needed). Set it to `in-progress` with the time.
  3. Implement the task exactly as the plan says (TDD steps), then make a local commit on your branch.
  4. Set the row to `review`, with a handoff note in `Notes`: what changed, anything the other lane must know, and the test command you ran.
  5. Re-read your inbox (a `FIX` there comes before new work), then go back to step 1. Stop only when nothing assigned is ready, and say so. Don't start unassigned work.
- **Inbox:** the coordinator sends each lane instructions in `$COORD/inbox/<lane>.md` (append-only, newest message last, with `STATUS: WAIT | GO | STOP | FIX`). **Workers read their inbox at the start of every task and obey the latest STATUS.** `STOP` means finish nothing more, commit what is consistent, and report. `FIX` lists corrections to apply before continuing.
- **Interface changes:** if a task can't follow its plan Interfaces block, the worker writes `INTERFACE CHANGE: <what/why>` in Notes, sets the row to `blocked`, and **stops**. Only the coordinator unblocks it.
- **Sync points**, where the coordinator merges into the local `main` and the lanes rebase:
  1. after Task 1 (done by Lane A in `.worktrees/lane-a`), before Lane B's worktree is created, so Lane B starts from the scaffold;
  2. Task 6 needs Lane B's Tasks 2 and 5, so merge Lane B before Lane A starts 6;
  3. Task 10 needs Lane A's Tasks 6, 7 and 9, so merge Lane A before Lane B starts 10;
  4. Task 11 runs after everything is merged.
- **Hot shared files** both lanes may edit: `gradle/libs.versions.toml`, `app/build.gradle.kts`, `AndroidManifest.xml`, `res/values*/strings.xml`, `di/AppModule.kt`, `assets/models/models.json`, `scripts/fetch-models.sh`.
  - Keep edits to them minimal and additive, and don't reorder or reformat existing lines.
  - Put them in a separate commit (`chore(shared): …`) so conflicts are easy to resolve.
- `scripts/agents-status.sh` prints worktrees, how far each branch is ahead of or behind `main`, the board, and the device-lock holder. The coordinator runs it at the start of every coordination turn.

### Shared machine resources
- **Physical phone: exclusively Lane A's** (user rule, 2026-11-07). Only Lane A installs the APK or runs instrumented tests on the real Android 17 phone, so the phone needs no lock. Lane B and the coordinator never use the phone. They run JVM tests or use the emulator, and any phone check they need is assigned to Lane A through the board/inbox.
- **Emulator:** shared, guarded by the lock. Take it with `mkdir "$COORD/device.lock"` and write your lane name into `$COORD/device.lock/owner`. If that fails, wait and retry. Release it with `rm -rf "$COORD/device.lock"` when done, including after a failure. Wrap runs in `trap 'rm -rf "$COORD/device.lock"' EXIT` so a killed script can't leave a stale lock. Always pass `-s <serial>` / `ANDROID_SERIAL` so Gradle and adb target the right device, the emulator **or** the phone, never both. Pure JVM tests (`testDebugUnitTest`) need no lock.
- **Don't run `./gradlew --stop`** (it kills the other agent's daemon and build), `adb kill-server` or `adb uninstall`, and don't clear the app's data while another agent may be testing.
- `~/.gradle` (caches, JDKs) is shared and safe for concurrent builds. Each worktree has its own `build/` output.

## Build and install

CI: `.github/workflows/test.yml` runs the tests on every pull request into `main` and on `main` (only `main` saves the Rust caches). Releases are manual: Actions → Release → Run workflow (or `gh workflow run release.yml -f bump=patch|minor|major|none`) raises `VERSION` with `scripts/bump-version.sh`, commits it to `main`, builds every platform without tests and publishes `vX.Y.Z`. Starting a release is outward-facing: only when the user asks.

```bash
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Architecture

The pipeline runs on its own coroutine dispatcher, never on the main thread:

Playback capture (16 kHz mono PCM16, about 100 ms chunks, converted to float [-1, 1]; originally the mic in the README) → Silero VAD → Rust core segmenter (`voicetrans_core::segmenter`, through UniFFI `FfiSegmenter`) → SenseVoice int8 (sherpa-onnx offline recognizer; partials are re-decodes every 1 s, the Final is one decode of the sentence) → `LanguageDetector` → `Translator` (`RustTranslator` → Rust core `NmtTranslator`) → Compose subtitle UI

Key rules that span modules:
- **Only `AsrEvent.Final` is translated.** `Partial` results are only displayed, in grey at the end of the list.
- Final sentences go into one sequential translation queue (a `Channel`), so translations never run in parallel.
- Every layer talks through an interface (`Translator`, `LanguageDetector`, and later `Speaker` for TTS), so engines can be swapped without touching the UI. The reference signatures for `AsrEvent`, `SourceLang`, `Translator` and `Utterance` are in README §4.
- Language detection is a heuristic: if 30% or more of the characters are CJK (`一-鿿`), the sentence is ZH; otherwise it is EN.
- Create native engines once, reuse them, and release them in `onDestroy`. ASR uses `numThreads = 2`.
- `TranslationSession` runs inside a Foreground Service with `foregroundServiceType="mediaProjection"`. It must be started from the foreground right after the user's capture consent. Its notification has a Stop button and shows the latest translation.

Planned modules: `app/`, `core/audio`, `core/model`, `feature/asr`, `feature/translate/{api,rust,nmt}`, `rust/crates/{voicetrans-core,voicetrans-ffi,voicetrans-desktop}`, `feature/tts`, `feature/session`, `feature/ui`. The stack is Kotlin, Compose with Material 3, Hilt, Coroutines with Flow, and DataStore. Room is optional, for history.

## Models

- **No model file is in the repo or the APK.** `app/src/main/assets/models/models.json` is the catalog (URL, SHA-256, size per file) and the only place for model URLs and checksums. The files are release assets of `thanhngochoang/image-generator-model` (tag in `"release"`). Never hard-code a model URL anywhere else.
- **Android:** `core/model/ModelStore` downloads the `files` (ASR, VAD, tagging) and `nmt` (envit5 int8 for English, HachimiMT zh-vi int8 for Chinese, both graph-pre-optimized for ONNX Runtime 1.28) groups into `filesDir/models` when the user taps Download on the first-run screen, verifies each SHA-256, and resumes interrupted downloads. The Live screen stays blocked until `ModelState.Ready`. Translation runs in the Rust core (`rust/crates/voicetrans-core`, `nmt::translator::NmtTranslator`) through the Kotlin adapter `RustTranslator` (UniFFI, `libvoicetrans_ffi.so`), which loads each language's engine lazily (first sentence, or at session start for a fixed source language) and releases it after 2 minutes idle or under memory pressure. Engines read absolute file paths (sherpa-onnx with a null `AssetManager`; the Rust core loads sherpa's bundled `libonnxruntime.so` by soname) and create their native objects on first use, so constructing them never needs the files. After the download the app works offline.
- **Shared with the user's other apps** (decided 2026-12-24 at the user's request; contract in `docs/shared-models.md`, keep its names exactly): files are identified by SHA-256 and looked up in order: own copy, shared folder (Android `SharedModels/sha256/<hex>` with optional All files access, symlinked from `filesDir/models`; desktop `<base>/sha256/<hex>` hard-linked from the models folder), another app's signature-protected provider `${applicationId}.sharedmodels` (Android), then the catalog URL.
- **Desktop:** `model_manager.rs` reads the same `models.json` (`files` and `nmt` groups) and downloads missing files on first run. The desktop app translates offline through `voicetrans-core` (same engines as Android; no network translation).
- **Tests and CI:** `scripts/fetch-models.sh` downloads the catalog into `build/models/` (override with `VOICETRANS_MODELS_DIR`); it fills the models for the Rust core tests (`cd rust && cargo test -p voicetrans-core`; tokenizer goldens in `app/src/test/resources/nmt/`) and the instrumented tests, and CI runs the script before the unit tests. Rust tests that need ONNX Runtime are `#[ignore]` and need `VOICETRANS_ORT_LIB` (path to a host `libonnxruntime` dylib/so); host tests read models from `VOICETRANS_MODELS_DIR`. Instrumented tests get the models through `TestModels.dir()`, which downloads them in the same run.
- **Publishing a new model set:** `scripts/build-models.sh` rebuilds it from the original sources (`scripts/models-upstream.json`, `scripts/export-nmt.py`) into `build/models/`; `scripts/publish-models.py <tag> --upload` creates the release and rewrites `models.json`. Commit the regenerated goldens (`app/src/test/resources/nmt/`, `app/src/androidTest/assets/nmt/`) with it.

## Samsung / One UI

One UI kills foreground services aggressively. Request `ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` when the first session starts, and tell the user to set Battery to Unrestricted and to keep the app off the Sleeping apps lists. The acceptance criteria (README §9) include 30 minutes running with the screen off, a sentence translated in under 1 s in airplane mode, at least 95% correct language badges, and no network requests during translation.

## Planned tests

- Unit tests: `LanguageDetector`, `ModelManager` (checksum and state), and the translation queue.
- Instrumented tests: the pipeline fed from sample EN and ZH WAV files, not the microphone.
