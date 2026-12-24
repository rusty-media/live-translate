use egui::{Color32, RichText, Rounding, Stroke, ViewportBuilder, ViewportId};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use voicetrans_core::overlay::{
    BilingualLines, LineOrder, MonitorBounds, MonitorInfo, OverlayMode, SubtitleBlock,
};
use voicetrans_core::session::UtteranceKind;
use voicetrans_core::translate::{SourceLang, SourceMode};

use crate::config::{AppConfig, BG_OPACITY_MAX, BG_OPACITY_MIN};
use crate::model_manager::{self, CacheStats, EngineState, ModelPackId, ModelPackStatus};
use crate::pipeline::{self, PipelineEvent};
use crate::platform;
use crate::tray::{AppTray, TrayAction};
use crate::ui_theme::{
    self, regular, semibold, ButtonKind, ACCENT, ACCENT_SOFT, BG_CANVAS, STATUS_GREEN, TEXT_DANGER, TEXT_PRIMARY,
    TEXT_SECONDARY,
};

static SHOW_MAIN_REQUESTED: AtomicBool = AtomicBool::new(false);
static EGUI_CTX: std::sync::OnceLock<egui::Context> = std::sync::OnceLock::new();

pub fn register_egui_context(ctx: egui::Context) {
    let _ = EGUI_CTX.set(ctx);
}

/// Brings the main window up, from any thread.
pub fn request_show_main() {
    SHOW_MAIN_REQUESTED.store(true, Ordering::SeqCst);
    wake_main_window();
}

/// Has the main window drawn even if it is in the tray: Windows does not draw a hidden window, so it is shown first.
pub fn wake_main_window() {
    platform::show_main_window_native();
    if let Some(ctx) = EGUI_CTX.get() {
        ctx.request_repaint();
    }
}

/// Window titles; the native helpers find their windows by them, so each is unique.
pub const MAIN_TITLE: &str = "VoiceTrans VI — Phụ đề trực tiếp";
const SETTINGS_TITLE: &str = "VoiceTrans VI — Cài đặt";
const FLOAT_TITLE: &str = "VoiceTrans Subtitle";

const SETTINGS_SIZE: [f32; 2] = [560.0, 600.0];
const SETTINGS_MIN_SIZE: [f32; 2] = [520.0, 400.0];

fn settings_viewport_id() -> ViewportId {
    ViewportId::from_hash_of("voicetrans_settings")
}

/// The float sub's window, shared by everything that repaints or moves it.
pub fn float_viewport_id() -> ViewportId {
    ViewportId::from_hash_of("voicetrans_float_sub")
}

/// Repaints every window (Settings is drawn with the main one); callable from any thread.
fn wake_ui() {
    if let Some(ctx) = EGUI_CTX.get() {
        ctx.request_repaint();
        ctx.request_repaint_of(float_viewport_id());
    }
}

/// The float sub's initial size, in points. Its height then follows its text.
const FLOAT_SUB_SIZE: (i32, i32) = (680, 130);

#[derive(Clone)]
pub struct SharedOverlayState {
    pub config: AppConfig,
    pub blocks: Vec<SubtitleBlock>,
    pub history: Vec<SubtitleBlock>,
    pub partial: Option<String>,
    /// Draft translation of [`Self::partial`], replaced by the sentence's translation once it ends.
    pub partial_translation: Option<String>,
    /// The language whose translation model is loading, if any.
    pub loading_model: Option<SourceLang>,
    pub capture_warning: Option<String>,
    pub float_visible: bool,
    pub is_capturing: bool,
    pub audio_level: f32,
    pub audio_db: f32,
    pub monitors: Vec<MonitorInfo>,
    pub pending_position: Option<(i32, i32)>,
    pub hwnd_initialized: bool,
}

impl SharedOverlayState {
    /// Applies one pipeline event to the subtitle state.
    fn apply_pipeline_event(&mut self, ev: PipelineEvent) {
        match ev {
            PipelineEvent::Partial(p) => {
                self.partial = Some(p);
            }
            PipelineEvent::DraftTranslated(t) => {
                // A draft that lands after its sentence ended (no partial on screen) is stale.
                if self.partial.is_some() {
                    self.partial_translation = Some(t);
                }
            }
            PipelineEvent::Warning(w) => {
                self.capture_warning = Some(w);
            }
            PipelineEvent::LoadingModel(lang) => {
                self.loading_model = lang;
            }
            PipelineEvent::Translated { id, result } => {
                for b in self
                    .blocks
                    .iter_mut()
                    .chain(self.history.iter_mut())
                    .filter(|b| b.id == id)
                {
                    match &result {
                        Ok(t) => b.translation_text = Some(t.clone()),
                        Err(_) => b.failed = true,
                    }
                }
                if let Err(e) = result {
                    self.capture_warning = Some(format!("Lỗi dịch: {e}"));
                }
            }
            PipelineEvent::Utterance(u) => {
                self.partial = None;
                self.partial_translation = None;
                self.capture_warning = None;
                let block = SubtitleBlock {
                    id: u.id,
                    kind: u.kind,
                    source_text: u.source,
                    source_lang: u.source_lang,
                    target_lang: u.target_lang,
                    translation_text: u.translation,
                    is_newest: true,
                    failed: u.translation_failed,
                };
                for b in &mut self.blocks {
                    b.is_newest = false;
                }
                self.blocks.push(block.clone());
                if self.blocks.len() > 2 {
                    let drain_n = self.blocks.len() - 2;
                    self.blocks.drain(..drain_n);
                }
                self.history.push(block);
            }
        }
    }

    /// The session stopped: its translation worker ends without reporting the sentences it still had, so
    /// those rows would wait forever. Marks them failed (shown as "Lỗi dịch").
    fn on_session_stopped(&mut self) {
        self.is_capturing = false;
        self.partial = None;
        self.partial_translation = None;
        self.loading_model = None;
        for b in self.blocks.iter_mut().chain(self.history.iter_mut()) {
            if b.kind == UtteranceKind::Speech && b.translation_text.is_none() && !b.failed {
                b.failed = true;
            }
        }
    }
}

pub struct VoiceTransApp {
    shared: Arc<Mutex<SharedOverlayState>>,
    engine_state: Arc<Mutex<EngineState>>,
    models_dir: std::path::PathBuf,
    is_capturing_flag: Arc<AtomicBool>,
    /// `config.noise_suppression`, for the running pipeline.
    noise_suppression: Arc<AtomicBool>,
    audio_rx: Option<mpsc::Receiver<Vec<f32>>>,
    pipeline_audio_tx: Option<mpsc::Sender<Vec<f32>>>,
    pipeline_event_rx: Option<std::sync::mpsc::Receiver<PipelineEvent>>,
    capture_handle: Option<std::thread::JoinHandle<()>>,
    pipeline_handle: Option<std::thread::JoinHandle<()>>,
    tray: Option<AppTray>,
    /// Whether the main window is shown rather than hidden in the tray.
    main_visible: bool,
    /// Whether the Settings window exists. It belongs to the main window and closes with it.
    settings_open: bool,
    /// Asked for from the tray: open Settings on the next frame, once the main window is up behind it.
    settings_requested: bool,
    float_window: FloatWindow,
    export_notice: Option<String>,
    /// Measured when Settings opens, after a cleanup and when a download starts or ends, not every frame.
    cache_stats: CacheStats,
    cache_measured_downloading: bool,
    /// Outcome of the last cleanup: a message, or what could not be deleted.
    cache_notice: Option<Result<String, String>>,
    /// The model list, measured together with `cache_stats`.
    packs: Vec<ModelPackStatus>,
    /// Outcome of the last single-model deletion.
    pack_notice: Option<Result<String, String>>,
    /// What the last download was for, so a retry covers a model that only the user asked for.
    last_download: Vec<ModelPackId>,
    float_viewport_id: ViewportId,
}

/// Where the float sub's native window is in its life; eframe creates it at the end of the frame that first shows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatWindow {
    None,
    Creating,
    Created,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheScope {
    Temp,
    All,
}

/// Decimal megabytes, as Finder and the download sizes use.
fn format_mb(bytes: u64) -> String {
    match bytes {
        0 => "0 MB".to_owned(),
        1..=99_999 => "< 0.1 MB".to_owned(),
        _ => format!("{:.1} MB", bytes as f64 / 1e6),
    }
}

impl VoiceTransApp {
    pub fn new(
        config: AppConfig,
        is_capturing_flag: Arc<AtomicBool>,
        tray: Option<AppTray>,
    ) -> Self {
        let monitors_list = platform::enumerate_monitors();
        let init_pos = MonitorBounds::resolve_position(
            config.overlay_position.as_ref(),
            &monitors_list,
            FLOAT_SUB_SIZE.0,
            FLOAT_SUB_SIZE.1,
        );
        let source_mode = config.source_mode;
        let noise_suppression = Arc::new(AtomicBool::new(config.noise_suppression));
        let shared = Arc::new(Mutex::new(SharedOverlayState {
            config,
            blocks: Vec::new(),
            history: Vec::new(),
            partial: None,
            partial_translation: None,
            loading_model: None,
            capture_warning: None,
            float_visible: true,
            is_capturing: false,
            audio_level: 0.0,
            audio_db: -120.0,
            monitors: monitors_list,
            pending_position: Some(init_pos),
            hwnd_initialized: false,
        }));
        let models_dir = model_manager::resolve_models_dir();
        let last_download = model_manager::packs_to_download(&models_dir, source_mode);
        let engine_state = Arc::new(Mutex::new(EngineState::Ready));
        if !last_download.is_empty() {
            model_manager::spawn_download_packs(
                models_dir.clone(),
                last_download.clone(),
                engine_state.clone(),
                wake_ui,
            );
        }

        Self {
            shared,
            engine_state,
            models_dir,
            is_capturing_flag,
            noise_suppression,
            audio_rx: None,
            pipeline_audio_tx: None,
            pipeline_event_rx: None,
            capture_handle: None,
            pipeline_handle: None,
            tray,
            main_visible: true,
            settings_open: false,
            settings_requested: false,
            float_window: FloatWindow::None,
            export_notice: None,
            cache_stats: CacheStats::default(),
            cache_measured_downloading: false,
            cache_notice: None,
            packs: Vec::new(),
            pack_notice: None,
            last_download,
            float_viewport_id: float_viewport_id(),
        }
    }

    /// Changes the shared state and shows it on both windows.
    fn edit(&self, change: impl FnOnce(&mut SharedOverlayState)) {
        if let Ok(mut st) = self.shared.lock() {
            change(&mut st);
        }
        wake_ui();
    }

    /// Changes a setting and saves it.
    fn edit_config(&self, change: impl FnOnce(&mut AppConfig)) {
        self.edit(|st| {
            change(&mut st.config);
            st.config.save();
        });
    }

    /// Applies a slider live, and writes the settings file once the drag ends rather than on every step.
    fn apply_slider(&self, resp: &egui::Response, change: impl FnOnce(&mut AppConfig)) {
        if resp.changed() {
            self.edit(|st| change(&mut st.config));
        }
        if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
            self.edit(|st| st.config.save());
        }
    }

    fn source_mode(&self) -> SourceMode {
        self.shared.lock().map(|s| s.config.source_mode).unwrap_or_default()
    }

    /// Downloads what the source language needs, and after a failure also what that download was for.
    fn start_download(&mut self) {
        let mut packs = model_manager::packs_to_download(&self.models_dir, self.source_mode());
        if self.engine_state.lock().is_ok_and(|g| matches!(*g, EngineState::Error(_))) {
            for pack in &self.last_download {
                if !packs.contains(pack) {
                    packs.push(*pack);
                }
            }
        }
        self.last_download = packs.clone();
        model_manager::spawn_download_packs(self.models_dir.clone(), packs, self.engine_state.clone(), wake_ui);
    }

    /// Looks at the disk again, unless a download is running. Only what the source language needs counts as missing.
    fn refresh_engine_state(&self) {
        let missing = model_manager::missing_packs(&self.models_dir, self.source_mode());
        if let Ok(mut g) = self.engine_state.lock() {
            if !matches!(*g, EngineState::Downloading { .. }) {
                *g = if missing.is_empty() {
                    EngineState::Ready
                } else {
                    EngineState::Missing(missing.iter().map(|p| p.name().to_owned()).collect())
                };
            }
        }
    }

    fn is_downloading(&self) -> bool {
        self.engine_state.lock().is_ok_and(|g| matches!(*g, EngineState::Downloading { .. }))
    }

    fn measure_cache(&mut self) {
        self.cache_measured_downloading = self.is_downloading();
        self.cache_stats = model_manager::inspect_cache(&self.models_dir);
        self.packs = model_manager::inspect_model_packs(&self.models_dir);
    }

    /// Measures the disk again when a download has started or ended. One that ended well may have been for a model
    /// the source language does not need, so what is still missing is looked up too.
    fn sync_download_state(&mut self) {
        if self.is_downloading() == self.cache_measured_downloading {
            return;
        }
        if self.engine_state.lock().is_ok_and(|g| *g == EngineState::Ready) {
            self.refresh_engine_state();
        }
        self.measure_cache();
    }

    /// Whether model files may be deleted or replaced now.
    fn models_in_use(&self) -> bool {
        self.is_downloading() || self.is_capturing_flag.load(Ordering::SeqCst)
    }

    fn download_pack(&mut self, pack: ModelPackId) {
        if self.is_downloading() {
            return;
        }
        self.pack_notice = None;
        self.last_download = vec![pack];
        model_manager::spawn_download_pack(self.models_dir.clone(), pack, self.engine_state.clone(), wake_ui);
    }

    fn redownload_pack(&mut self, pack: ModelPackId) {
        if self.models_in_use() {
            return;
        }
        self.pack_notice = None;
        self.last_download = vec![pack];
        model_manager::force_redownload_pack(self.models_dir.clone(), pack, self.engine_state.clone(), wake_ui);
    }

    fn delete_pack(&mut self, pack: ModelPackId) {
        if self.models_in_use() {
            return;
        }
        let result = model_manager::delete_model_pack(&self.models_dir, pack);
        self.pack_notice = Some(result.map(|freed| format!("Đã giải phóng {}.", format_mb(freed))));
        self.refresh_engine_state();
        self.measure_cache();
        wake_ui();
    }

    /// Frees disk space, unless the files are in use. Clearing everything leaves the engine `Missing`, so the
    /// banner offers the download again.
    fn clear_cache(&mut self, scope: CacheScope) {
        let capturing = self.is_capturing_flag.load(Ordering::SeqCst);
        if self.is_downloading() || (scope == CacheScope::All && capturing) {
            return;
        }
        let result = match scope {
            CacheScope::Temp => model_manager::clear_temp_cache(&self.models_dir),
            CacheScope::All => model_manager::clear_all_models_cache(&self.models_dir),
        };
        self.pack_notice = None;
        self.cache_notice = Some(result.map(|freed| format!("Đã giải phóng {}.", format_mb(freed))));
        self.refresh_engine_state();
        self.measure_cache();
        wake_ui();
    }

    /// Whether a session can start. If not, says why, and downloads the models the source language needs.
    fn ready_to_capture(&mut self) -> bool {
        // First: a second download must not start over the running one.
        let warning = if self.is_downloading() {
            "Đang tải Engine & Model AI, vui lòng đợi hoàn tất trước khi thu âm."
        } else if !model_manager::missing_packs(&self.models_dir, self.source_mode()).is_empty() {
            self.start_download();
            "Phát hiện thiếu Engine/Model AI — đang tự động tải lại..."
        } else {
            return true;
        };
        if let Ok(mut st) = self.shared.lock() {
            st.capture_warning = Some(warning.into());
        }
        false
    }

    fn toggle_capture(&mut self) {
        let currently = self.is_capturing_flag.load(Ordering::SeqCst);
        if currently {
            self.is_capturing_flag.store(false, Ordering::SeqCst);
            self.audio_rx = None;
            self.pipeline_audio_tx = None;
            self.pipeline_event_rx = None;
            if let Some(handle) = self.capture_handle.take() {
                let _ = handle.join();
            }
            if let Some(handle) = self.pipeline_handle.take() {
                let _ = handle.join();
            }
            if let Ok(mut st) = self.shared.lock() {
                st.on_session_stopped();
            }
        } else {
            if !self.ready_to_capture() {
                return;
            }

            let (tx, rx) = mpsc::channel(64);
            let (pipe_tx, pipe_rx) = mpsc::channel(128);
            let (ev_tx, ev_rx) = std::sync::mpsc::channel();
            let source_mode = self.source_mode();

            self.is_capturing_flag.store(true, Ordering::SeqCst);
            self.audio_rx = Some(rx);
            self.pipeline_audio_tx = Some(pipe_tx);
            self.pipeline_event_rx = Some(ev_rx);
            self.capture_handle = Some(platform::start_audio_capture(
                self.is_capturing_flag.clone(),
                tx,
            ));
            self.pipeline_handle = Some(pipeline::spawn_asr_translate_pipeline(
                self.models_dir.clone(),
                source_mode,
                self.noise_suppression.clone(),
                self.is_capturing_flag.clone(),
                pipe_rx,
                ev_tx,
                wake_ui,
            ));
            if let Ok(mut st) = self.shared.lock() {
                st.capture_warning = None;
                st.is_capturing = true;
                st.partial = Some("Đang lắng nghe âm thanh hệ thống...".into());
            }
        }
    }

    /// Saves the new source language. A running session restarts so the pipeline picks it up (it keeps
    /// only that language's model and preloads it).
    fn set_source_mode(&mut self, mode: SourceMode) {
        let changed = match self.shared.lock() {
            Ok(mut st) if st.config.source_mode != mode => {
                st.config.source_mode = mode;
                st.config.save();
                true
            }
            _ => false,
        };
        if changed {
            self.refresh_engine_state();
        }
        if changed && self.is_capturing_flag.load(Ordering::SeqCst) {
            self.toggle_capture();
            self.toggle_capture();
        }
    }

    /// Saves the choice; a running session follows it from the next audio chunk on.
    fn set_noise_suppression(&self, on: bool) {
        self.noise_suppression.store(on, Ordering::Relaxed);
        self.edit_config(|c| c.noise_suppression = on);
    }

    fn load_demo_blocks(&self) {
        self.edit(|st| {
            let demo = vec![
                SubtitleBlock {
                    id: pipeline::next_utterance_id(),
                    kind: UtteranceKind::Speech,
                    source_text: "Welcome to VoiceTrans!".into(),
                    source_lang: SourceLang::En,
                    target_lang: "vi".into(),
                    translation_text: Some("Chào mừng đến với VoiceTrans!".into()),
                    is_newest: false,
                    failed: false,
                },
                SubtitleBlock {
                    id: pipeline::next_utterance_id(),
                    kind: UtteranceKind::Speech,
                    source_text: "支持多显示器，随时长按拖动字幕。".into(),
                    source_lang: SourceLang::Zh,
                    target_lang: "vi".into(),
                    translation_text: Some(
                        "Hỗ trợ nhiều màn hình, nhấn giữ để kéo phụ đề bất cứ lúc nào.".into(),
                    ),
                    is_newest: true,
                    failed: false,
                },
            ];
            st.blocks = demo.clone();
            st.history = demo;
        });
        self.show_float_sub();
    }

    /// Back to the default place, on the primary monitor.
    fn reset_float_position(&self) {
        self.show_float_sub();
        self.edit(|st| {
            st.monitors = platform::enumerate_monitors();
            st.config.overlay_position = None;
            st.pending_position =
                Some(MonitorBounds::resolve_position(None, &st.monitors, FLOAT_SUB_SIZE.0, FLOAT_SUB_SIZE.1));
            st.hwnd_initialized = false;
            st.config.save();
        });
    }

    fn set_locked(&self, ctx: &egui::Context, locked: bool) {
        self.edit_config(|c| c.is_locked = locked);
        // A hidden float sub has no window; it takes the lock when it is shown again.
        if self.shared.lock().is_ok_and(|s| s.float_visible) {
            platform::set_float_locked(ctx, locked);
        }
    }

    fn set_float_visible(&self, ctx: &egui::Context, visible: bool) {
        if visible {
            self.show_float_sub();
        } else {
            platform::set_float_locked(ctx, false);
            self.edit(|st| st.float_visible = false);
        }
    }

    /// Showing the float sub creates its window anew: have it set up again, where the user left it.
    fn show_float_sub(&self) {
        self.edit(|st| {
            if !st.float_visible {
                st.float_visible = true;
                st.hwnd_initialized = false;
                st.monitors = platform::enumerate_monitors(); // its monitor may have come or gone since
                st.pending_position = Some(MonitorBounds::resolve_position(
                    st.config.overlay_position.as_ref(),
                    &st.monitors,
                    FLOAT_SUB_SIZE.0,
                    FLOAT_SUB_SIZE.1,
                ));
            }
        });
    }

    fn show_main(&mut self, ctx: &egui::Context) {
        self.main_visible = true;
        platform::show_main_window_native();
        ctx.send_viewport_cmd_to(ViewportId::ROOT, egui::ViewportCommand::Visible(true));
        ctx.send_viewport_cmd_to(ViewportId::ROOT, egui::ViewportCommand::Minimized(false));
        ctx.send_viewport_cmd_to(ViewportId::ROOT, egui::ViewportCommand::Focus);
    }

    /// Hides the main window, and closes Settings with it.
    fn hide_to_tray(&mut self, ctx: &egui::Context) {
        self.main_visible = false;
        self.settings_open = false;
        self.settings_requested = false;
        platform::hide_main_window_native();
        ctx.send_viewport_cmd_to(ViewportId::ROOT, egui::ViewportCommand::Visible(false));
    }

    /// Settings belongs to the main window, so that one is shown first if it is in the tray.
    fn open_settings_from_tray(&mut self, ctx: &egui::Context) {
        if !self.main_visible {
            self.show_main(ctx);
        }
        self.settings_requested = true;
        ctx.request_repaint();
    }

    /// Opens the Settings window, or brings the open one to the front.
    fn open_settings(&mut self, ctx: &egui::Context) {
        let id = settings_viewport_id();
        if !self.settings_open {
            self.settings_open = true;
            self.refresh_engine_state();
            self.measure_cache();
            self.cache_notice = None;
            self.pack_notice = None;
            // Dark native title bar, whatever the system theme. Kept until the window exists.
            ctx.send_viewport_cmd_to(id, egui::ViewportCommand::SetTheme(egui::SystemTheme::Dark));
        }
        ctx.send_viewport_cmd_to(id, egui::ViewportCommand::Minimized(false));
        ctx.send_viewport_cmd_to(id, egui::ViewportCommand::Focus);
        ctx.request_repaint();
    }
}

/// What each window is cleared to before egui paints. Fully transparent on every platform, so the float sub (a
/// transparent window) shows exactly its frame at the user's opacity; the main window paints an opaque panel over
/// it anyway.
fn viewport_clear_color() -> [f32; 4] {
    [0.0; 4]
}

impl eframe::App for VoiceTransApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        viewport_clear_color()
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.is_capturing_flag.store(false, Ordering::SeqCst);
        platform::stop_hooks();
        std::process::exit(0);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        static MAIN_HWND_INIT: AtomicBool = AtomicBool::new(false);
        if !MAIN_HWND_INIT.swap(true, Ordering::SeqCst) {
            platform::init_main_window(MAIN_TITLE);
        }
        if self.float_window == FloatWindow::Creating {
            platform::end_float_creation(FLOAT_TITLE);
            self.float_window = FloatWindow::Created;
        }
        if SHOW_MAIN_REQUESTED.swap(false, Ordering::SeqCst) {
            self.show_main(ctx);
        }
        if std::mem::take(&mut self.settings_requested) {
            self.open_settings(ctx);
        }

        if let Some(action) = self.tray.as_ref().and_then(|t| t.poll_action()) {
            match action {
                TrayAction::ShowMain => self.show_main(ctx),
                TrayAction::OpenSettings => self.open_settings_from_tray(ctx),
                TrayAction::ToggleFloatSub => {
                    let next = self
                        .shared
                        .lock()
                        .map(|s| !s.float_visible)
                        .unwrap_or(true);
                    self.set_float_visible(ctx, next);
                }
                TrayAction::ToggleLock => {
                    let next = self
                        .shared
                        .lock()
                        .map(|s| !s.config.is_locked)
                        .unwrap_or(false);
                    self.set_locked(ctx, next);
                }
                TrayAction::ToggleCapture => self.toggle_capture(),
                TrayAction::Quit => {
                    platform::stop_hooks();
                    std::process::exit(0);
                }
            }
        }

        if ctx.input(|i| i.viewport().close_requested()) {
            let minimize_to_tray = self
                .shared
                .lock()
                .map(|s| s.config.minimize_to_tray_on_close)
                .unwrap_or(true);
            if minimize_to_tray {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.hide_to_tray(ctx);
            } else {
                platform::stop_hooks();
                std::process::exit(0);
            }
        }

        let capturing = self.is_capturing_flag.load(Ordering::Relaxed);
        // The float sub is repainted when its text may have changed, not for every block of audio.
        let mut subtitles_changed = false;
        if let Some(rx) = &mut self.audio_rx {
            let mut latest_rms: Option<f32> = None;
            while let Ok(samples) = rx.try_recv() {
                if !samples.is_empty() {
                    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
                    latest_rms = Some((sum_sq / samples.len() as f32).sqrt());
                    if let Some(pipe_tx) = &self.pipeline_audio_tx {
                        let _ = pipe_tx.try_send(samples);
                    }
                }
            }
            if let Some(rms) = latest_rms {
                let db = if rms > 1e-6 { 20.0 * rms.log10() } else { -120.0 };
                let norm = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
                if let Ok(mut st) = self.shared.lock() {
                    st.audio_level = norm;
                    st.audio_db = db;
                }
            }
        }

        if let Some(ev_rx) = &self.pipeline_event_rx {
            while let Ok(ev) = ev_rx.try_recv() {
                subtitles_changed = true;
                if let Ok(mut st) = self.shared.lock() {
                    st.apply_pipeline_event(ev);
                }
            }
        }

        // The capture could not start (e.g. macOS: no System Audio Recording permission): stop the session and say
        // why, instead of listening to nothing.
        if let Some(reason) = platform::take_capture_error() {
            if capturing {
                self.toggle_capture();
            }
            if let Ok(mut st) = self.shared.lock() {
                st.capture_warning = Some(reason);
            }
            subtitles_changed = true;
        }

        if subtitles_changed {
            ctx.request_repaint_of(self.float_viewport_id);
        }

        self.draw_windows(ctx);

        let float_visible = self
            .shared
            .lock()
            .map(|s| s.float_visible)
            .unwrap_or(true);
        if !float_visible {
            self.float_window = FloatWindow::None;
        }
        if float_visible {
            if self.float_window == FloatWindow::None {
                platform::begin_float_creation();
                self.float_window = FloatWindow::Creating;
                ctx.request_repaint(); // the next frame ends it
            }
            let shared_clone = self.shared.clone();
            let builder = ViewportBuilder::default()
                .with_title(FLOAT_TITLE)
                .with_decorations(false)
                .with_transparent(true)
                .with_always_on_top()
                .with_taskbar(false)
                .with_inner_size([FLOAT_SUB_SIZE.0 as f32, FLOAT_SUB_SIZE.1 as f32]);

            ctx.show_viewport_deferred(self.float_viewport_id, builder, move |ctx, _class| {
                render_float_sub_viewport(ctx, &shared_clone);
            });
        }

    }
}

/// The outcome of a cleanup, if there was one.
fn render_notice(ui: &mut egui::Ui, notice: &Option<Result<String, String>>) {
    let (text, color) = match notice {
        Some(Ok(text)) => (text, TEXT_PRIMARY),
        Some(Err(text)) => (text, TEXT_DANGER),
        None => return,
    };
    ui.label(RichText::new(text).size(12.0).color(color));
}

/// Side margin of the main window's content.
const WINDOW_MARGIN: f32 = 20.0;

impl VoiceTransApp {
    fn draw_windows(&mut self, ctx: &egui::Context) {
        self.sync_download_state();
        if self.main_visible {
            self.render_main_window(ctx);
        }
        self.show_settings_window(ctx);
    }

    /// The Settings window, while open. Closing it never closes the app.
    fn show_settings_window(&mut self, ctx: &egui::Context) {
        if !self.settings_open {
            return;
        }
        let builder = ViewportBuilder::default()
            .with_title(SETTINGS_TITLE)
            .with_decorations(true)
            .with_inner_size(SETTINGS_SIZE)
            .with_min_inner_size(SETTINGS_MIN_SIZE);
        ctx.show_viewport_immediate(settings_viewport_id(), builder, |ctx, _class| {
            self.render_settings_window(ctx);
            if ctx.input(|i| i.viewport().close_requested()) {
                self.settings_open = false;
                // The window goes away once the main window is drawn without it.
                ctx.request_repaint_of(ViewportId::ROOT);
            }
        });
    }

    fn render_main_window(&mut self, ctx: &egui::Context) {
        let snapshot = self.shared.lock().unwrap().clone();

        egui::TopBottomPanel::bottom("footer")
            .frame(
                egui::Frame::none()
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::symmetric(WINDOW_MARGIN, 12.0)),
            )
            .show_separator_line(false)
            .show(ctx, |ui| self.render_footer(ctx, ui));

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_CANVAS).inner_margin(egui::Margin {
                left: WINDOW_MARGIN,
                right: WINDOW_MARGIN,
                top: 16.0,
                bottom: 2.0, // room for the transcript card's outline
            }))
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                self.render_header(ctx, ui, &snapshot);
                ui.add_space(8.0);
                self.render_engine_banner(ui);
                self.render_session_card(ctx, ui, &snapshot);
                ui.add_space(10.0);
                self.render_transcript(ctx, ui, &snapshot);
            });
    }

    fn render_header(&mut self, ctx: &egui::Context, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new("VoiceTrans VI").font(semibold(19.0)).color(TEXT_PRIMARY));
                ui.label(
                    RichText::new("Phụ đề và bản dịch trực tiếp, chạy offline")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui_theme::button(ui, "Cài đặt", ButtonKind::Secondary).clicked() {
                    self.open_settings(ctx);
                }
                if snapshot.is_capturing {
                    ui_theme::status_pill(ui, "Đang thu âm", STATUS_GREEN);
                } else {
                    ui_theme::status_pill(ui, "Sẵn sàng", TEXT_SECONDARY);
                }
            });
        });
    }

    /// Shown only while engine or model files are missing, downloading or failed.
    fn render_engine_banner(&mut self, ui: &mut egui::Ui) {
        let state = self.engine_state.lock().map(|g| g.clone()).unwrap_or(EngineState::Checking);
        let (message, action) = match state {
            EngineState::Downloading { progress, detail } => {
                ui_theme::card(ui, None, |ui| {
                    ui.label(RichText::new(detail).size(12.5).color(TEXT_PRIMARY));
                    ui.add(
                        egui::ProgressBar::new(progress.clamp(0.0, 1.0))
                            .desired_height(6.0)
                            .rounding(Rounding::same(3.0))
                            .fill(ACCENT),
                    );
                });
                ui.add_space(8.0);
                return;
            }
            EngineState::Missing(list) => {
                (format!("Thiếu mô hình: {}", list.join(", ")), "Tải model")
            }
            EngineState::Error(err) => (format!("Lỗi tải Engine: {err}"), "Thử lại"),
            _ => return,
        };
        ui_theme::card(ui, None, |ui| {
            ui.label(RichText::new(message).size(12.5).color(TEXT_DANGER));
            if ui_theme::button(ui, action, ButtonKind::Secondary).clicked() {
                self.start_download();
            }
        });
        ui.add_space(8.0);
    }

    /// The live controls: the main action and what the app hears, the language, and the float sub.
    fn render_session_card(&mut self, ctx: &egui::Context, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        ui_theme::card(ui, None, |ui| {
            ui.horizontal(|ui| {
                let (label, kind) = if snapshot.is_capturing {
                    ("Dừng thu âm", ButtonKind::Danger)
                } else {
                    ("Bắt đầu thu âm", ButtonKind::Primary)
                };
                if ui_theme::button(ui, label, kind).clicked() {
                    self.toggle_capture();
                }
                ui.add_space(6.0);
                if snapshot.is_capturing {
                    let db_width = 62.0;
                    let width = (ui.available_width() - db_width - 8.0).max(40.0);
                    ui_theme::level_meter(ui, width, snapshot.audio_level);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{:.0} dBFS", snapshot.audio_db))
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                    });
                } else {
                    ui.label(
                        RichText::new("Nghe âm thanh đang phát trên máy và dịch sang tiếng Việt.")
                            .size(12.5)
                            .color(TEXT_SECONDARY),
                    );
                }
            });
            if let Some(warning) = &snapshot.capture_warning {
                ui.label(RichText::new(warning).size(12.0).color(TEXT_DANGER));
            }
            ui_theme::separator(ui);
            self.render_source_row(ui, snapshot);
            ui_theme::separator(ui);

            let (visible, locked) = (snapshot.float_visible, snapshot.config.is_locked);
            let state = match (visible, locked) {
                (false, _) => "Đang ẩn.",
                (true, false) => "Đang hiện. Nhấn giữ rồi kéo để di chuyển.",
                (true, true) => LOCKED_HINT,
            };
            ui_theme::row(ui, "Phụ đề nổi (Float Sub)", Some(state), |ui| {
                let label = if locked { "Mở khóa" } else { "Khóa" };
                if ui_theme::button(ui, label, ButtonKind::Secondary).clicked() {
                    self.set_locked(ctx, !locked);
                }
                let label = if visible { "Ẩn" } else { "Hiện" };
                if ui_theme::button(ui, label, ButtonKind::Secondary).clicked() {
                    self.set_float_visible(ctx, !visible);
                }
            });
        });
    }

    fn render_source_row(&mut self, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        ui_theme::row(ui, "Ngôn ngữ nguồn", Some("Dịch sang tiếng Việt."), |ui| {
            let modes = [SourceMode::Auto, SourceMode::En, SourceMode::Zh, SourceMode::Ja];
            let selected = modes.iter().position(|m| *m == snapshot.config.source_mode).unwrap_or(0);
            let labels = ["Tự động", "Anh", "Trung", "Nhật"];
            if let Some(i) = ui_theme::segmented(ui, "source", &labels, selected, false) {
                self.set_source_mode(modes[i]);
            }
        });
    }

    fn render_footer(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui_theme::button(ui, "Thu gọn, chỉ hiện Float Sub", ButtonKind::Secondary).clicked() {
                self.set_float_visible(ctx, true);
                self.hide_to_tray(ctx);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui_theme::button(ui, "Thoát", ButtonKind::Destructive).clicked() {
                    platform::stop_hooks();
                    std::process::exit(0);
                }
            });
        });
    }

    fn render_settings_window(&mut self, ctx: &egui::Context) {
        let snapshot = self.shared.lock().unwrap().clone();
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_CANVAS).inner_margin(egui::Margin {
                left: WINDOW_MARGIN,
                right: WINDOW_MARGIN,
                top: 14.0,
                bottom: 0.0,
            }))
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                // Widget animations are shared by all windows: keep these ids apart from the main window's.
                ui.push_id("settings", |ui| self.render_settings_cards(ui, &snapshot));
            });
    }

    fn render_settings_cards(&mut self, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            self.render_engine_banner(ui);
            self.render_appearance_card(ui, snapshot);
            ui.add_space(10.0);
            self.render_translation_card(ui, snapshot);
            ui.add_space(10.0);
            self.render_audio_card(ui, snapshot);
            ui.add_space(10.0);
            self.render_models_card(ui);
            ui.add_space(10.0);
            self.render_storage_card(ui);
            ui.add_space(10.0);
            ui_theme::card(ui, Some("Ứng dụng"), |ui| {
                let mut on = snapshot.config.minimize_to_tray_on_close;
                let title = "Thu gọn xuống khay khi đóng cửa sổ chính";
                ui_theme::row(ui, title, Some("Tắt để thoát hẳn khi đóng cửa sổ chính."), |ui| {
                    if ui_theme::switch(ui, &mut on, title) {
                        self.edit_config(|c| c.minimize_to_tray_on_close = on);
                    }
                });
            });
            ui.add_space(14.0);
        });
    }

    fn render_appearance_card(&self, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        let config = &snapshot.config;
        ui_theme::card(ui, Some("Giao diện phụ đề"), |ui| {
            ui_theme::row(ui, "Nội dung", None, |ui| {
                let modes = [OverlayMode::Bilingual, OverlayMode::TranslationOnly, OverlayMode::SourceOnly];
                let selected = modes.iter().position(|m| *m == config.mode).unwrap_or(0);
                if let Some(i) = ui_theme::segmented(ui, "mode", &modes.map(OverlayMode::label), selected, false) {
                    self.edit_config(|c| c.mode = modes[i]);
                }
            });
            ui_theme::separator(ui);

            ui_theme::row(ui, "Dòng trên cùng", None, |ui| {
                let orders = [LineOrder::SourceTop, LineOrder::TranslationTop];
                let selected = orders.iter().position(|o| *o == config.line_order).unwrap_or(0);
                if let Some(i) = ui_theme::segmented(ui, "order", &["Câu gốc", "Bản dịch"], selected, false) {
                    self.edit_config(|c| c.line_order = orders[i]);
                }
            });
            ui_theme::separator(ui);

            ui_theme::row(ui, "Cỡ chữ", None, |ui| {
                let mut size = config.text_size;
                let slider = egui::Slider::new(&mut size, 14.0..=48.0).step_by(1.0).fixed_decimals(0).suffix(" px");
                let resp = ui.add(slider);
                self.apply_slider(&resp, |c| c.text_size = size);
            });
            ui_theme::separator(ui);

            ui_theme::row(ui, "Độ đậm nền", Some("0% ẩn hẳn nền, chữ vẫn rõ nét."), |ui| {
                let mut opacity = config.bg_opacity;
                let resp = ui.add(bg_opacity_slider(&mut opacity));
                self.apply_slider(&resp, |c| c.bg_opacity = opacity);
            });
            ui_theme::separator(ui);

            ui_theme::row(ui, "Vị trí", Some("Cạnh dưới màn hình chính."), |ui| {
                if ui_theme::button(ui, "Đặt lại vị trí", ButtonKind::Secondary).clicked() {
                    self.reset_float_position();
                }
            });
        });
    }

    fn render_audio_card(&self, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        ui_theme::card(ui, Some("Âm thanh"), |ui| {
            let mut on = snapshot.config.noise_suppression;
            let title = "Lọc nhiễu & tách tạp âm";
            let hint = "Cắt tạp âm nền và tiếng ù tần số thấp trước khi nhận diện (RNNoise)";
            ui_theme::row(ui, title, Some(hint), |ui| {
                if ui_theme::switch(ui, &mut on, title) {
                    self.set_noise_suppression(on);
                }
            });
        });
    }

    fn render_translation_card(&mut self, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        ui_theme::card(ui, Some("Ngôn ngữ và model"), |ui| {
            self.render_source_row(ui, snapshot);
            ui_theme::separator(ui);

            let dir = &self.models_dir;
            let missing = model_manager::missing_packs(dir, snapshot.config.source_mode);
            let components = [
                ("Sherpa Engine", model_manager::resolve_sherpa_c_api_path(dir).exists()),
                ("ONNX Runtime", model_manager::resolve_ort_lib_path(dir).exists()),
                ("Silero VAD", dir.join("vad/silero_vad.onnx").exists()),
                (
                    "SenseVoice",
                    dir.join(model_manager::ASR_MODEL).exists() && dir.join(model_manager::ASR_TOKENS).exists(),
                ),
                ("Model dịch", missing.iter().all(|p| *p == ModelPackId::SpeechCore)),
            ];
            ui_theme::row(ui, "Engine và model", None, |ui| {
                if ui_theme::button(ui, "Kiểm tra lại", ButtonKind::Secondary).clicked() {
                    if missing.is_empty() {
                        self.refresh_engine_state();
                    } else {
                        self.start_download();
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                for (label, ok) in components {
                    ui_theme::check_item(ui, label, ok);
                }
            });
        });
    }

    /// Every model with its size, each downloaded and deleted on its own.
    fn render_models_card(&mut self, ui: &mut egui::Ui) {
        if self.packs.is_empty() {
            self.measure_cache();
        }
        let downloading = self.is_downloading();
        let capturing = self.is_capturing_flag.load(Ordering::SeqCst);
        let mut action: Option<(fn(&mut Self, ModelPackId), ModelPackId)> = None;
        ui_theme::card(ui, Some("Mô hình đã lượng tử hóa (int8)"), |ui| {
            for (i, pack) in self.packs.iter().enumerate() {
                if i > 0 {
                    ui_theme::separator(ui);
                }
                let size = if pack.installed {
                    format_mb(pack.disk_bytes)
                } else {
                    format!("Chưa tải · {}", format_mb(pack.expected_bytes))
                };
                ui_theme::tagged_row(ui, pack.name, pack.quantization, &size, |ui| {
                    if !pack.installed {
                        ui.add_enabled_ui(!downloading, |ui| {
                            if ui_theme::button(ui, "Tải", ButtonKind::Secondary).clicked() {
                                action = Some((Self::download_pack, pack.id));
                            }
                        });
                        return;
                    }
                    ui.add_enabled_ui(!downloading && !capturing, |ui| {
                        if ui_theme::button(ui, "Xóa", ButtonKind::Destructive).clicked() {
                            action = Some((Self::delete_pack, pack.id));
                        }
                        if ui_theme::button(ui, "Tải lại", ButtonKind::Secondary).clicked() {
                            action = Some((Self::redownload_pack, pack.id));
                        }
                    });
                });
            }
            let busy = if downloading {
                Some("Đang tải model, hãy đợi tải xong.")
            } else if capturing {
                Some("Dừng thu âm trước khi xóa hoặc tải lại.")
            } else {
                None
            };
            if let Some(busy) = busy {
                ui.label(RichText::new(busy).size(11.5).color(TEXT_SECONDARY));
            }
            render_notice(ui, &self.pack_notice);
        });
        if let Some((run, pack)) = action {
            run(self, pack);
        }
    }

    fn render_storage_card(&mut self, ui: &mut egui::Ui) {
        let downloading = self.is_downloading();
        let capturing = self.is_capturing_flag.load(Ordering::SeqCst);
        let stats = self.cache_stats;
        let mut clear = None;
        ui_theme::card(ui, Some("Lưu trữ & Cache"), |ui| {
            let title = format!("File tạm: {}", format_mb(stats.temp_bytes));
            let hint = if downloading {
                "Đang tải model, hãy đợi tải xong."
            } else {
                "Phần tải dở và file nén. Không ảnh hưởng model đang dùng."
            };
            ui_theme::row(ui, &title, Some(hint), |ui| {
                ui.add_enabled_ui(stats.temp_bytes > 0 && !downloading, |ui| {
                    if ui_theme::button(ui, "Dọn dẹp cache tạm", ButtonKind::Secondary).clicked() {
                        clear = Some(CacheScope::Temp);
                    }
                });
            });
            ui_theme::separator(ui);

            let title = format!("Dung lượng mô hình: {}", format_mb(stats.models_bytes));
            let hint = if downloading {
                "Đang tải model, hãy đợi tải xong.".to_owned()
            } else if capturing {
                "Dừng thu âm trước khi xóa.".to_owned()
            } else if stats.engine_bytes > 0 {
                format!("Cần tải lại để dùng tiếp. Giữ lại engine ({}).", format_mb(stats.engine_bytes))
            } else {
                "Cần tải lại để dùng tiếp.".to_owned()
            };
            ui_theme::row(ui, &title, Some(&hint), |ui| {
                ui.add_enabled_ui(stats.removable_bytes() > 0 && !downloading && !capturing, |ui| {
                    if ui_theme::button(ui, "Xóa toàn bộ", ButtonKind::Destructive).clicked() {
                        clear = Some(CacheScope::All);
                    }
                });
            });
            ui_theme::separator(ui);

            let path = self.models_dir.display().to_string();
            ui.add(egui::Label::new(RichText::new(&path).size(11.5).color(TEXT_SECONDARY)).truncate())
                .on_hover_text(path);
            render_notice(ui, &self.cache_notice);
        });
        if let Some(scope) = clear {
            self.clear_cache(scope);
        }
    }

    fn render_transcript(&mut self, ctx: &egui::Context, ui: &mut egui::Ui, snapshot: &SharedOverlayState) {
        ui.horizontal_wrapped(|ui| {
            if ui_theme::button(ui, "Sao chép tất cả", ButtonKind::Secondary).clicked() {
                ctx.copy_text(transcript_text(&snapshot.history));
                self.export_notice = Some("Đã sao chép toàn bộ cuộc trò chuyện.".into());
            }
            if ui_theme::button(ui, "Xuất .txt", ButtonKind::Secondary).clicked() {
                if let Some(user_dirs) = directories::UserDirs::new() {
                    let out_dir = user_dirs.document_dir().unwrap_or_else(|| user_dirs.home_dir());
                    let out_path = out_dir.join("VoiceTrans_Transcript.txt");
                    self.export_notice = Some(match std::fs::write(&out_path, transcript_text(&snapshot.history)) {
                        Ok(()) => format!("Đã lưu: {}", out_path.display()),
                        Err(e) => format!("Không lưu được {}: {e}", out_path.display()),
                    });
                }
            }
            if ui_theme::button(ui, "Nạp phụ đề mẫu", ButtonKind::Secondary).clicked() {
                self.load_demo_blocks();
            }
            if ui_theme::button(ui, "Xóa", ButtonKind::Destructive).clicked() {
                self.edit(|st| {
                    st.blocks.clear();
                    st.history.clear();
                    st.partial = None;
                    st.partial_translation = None;
                });
                self.export_notice = None;
            }
        });
        if let Some(msg) = &self.export_notice {
            ui.label(RichText::new(msg).size(12.0).color(ACCENT_SOFT));
        }
        ui.add_space(2.0);

        let look = BlockLook {
            text_size: 16.0,
            mode: OverlayMode::Bilingual,
            line_order: snapshot.config.line_order,
            shadow: 0,
        };
        ui_theme::card(ui, None, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
                if snapshot.history.is_empty() && snapshot.partial.is_none() {
                    ui.add_space(ui.available_height() * 0.32);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("Chưa có nội dung").font(semibold(15.0)).color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new("Bấm “Bắt đầu thu âm” rồi phát video hoặc cuộc họp trên máy.")
                                .size(12.5)
                                .color(TEXT_SECONDARY),
                        );
                    });
                    return;
                }
                for (i, block) in snapshot.history.iter().enumerate() {
                    if i > 0 {
                        ui_theme::separator(ui);
                    }
                    render_block(ui, block, &look, snapshot.loading_model);
                }
                if let Some(p) = &snapshot.partial {
                    ui.add_space(4.0);
                    ui.label(RichText::new(p).size(13.0).color(ACCENT_SOFT));
                    if let Some(t) = &snapshot.partial_translation {
                        ui.label(RichText::new(t).size(13.0).color(TEXT_SECONDARY));
                    }
                }
            });
        });
    }
}

/// The float sub's state while locked, and how it is moved then.
#[cfg(any(target_os = "windows", target_os = "macos"))]
const LOCKED_HINT: &str = "Đang khóa: nhấp chuột xuyên qua, nhấn giữ 0,4 giây để kéo.";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const LOCKED_HINT: &str = "Đang khóa: nhấp chuột xuyên qua. Mở khóa để di chuyển.";

/// 0 % (no background at all) to 95 %.
fn bg_opacity_slider(opacity: &mut f32) -> egui::Slider<'_> {
    egui::Slider::new(opacity, BG_OPACITY_MIN..=BG_OPACITY_MAX)
        .step_by(0.01)
        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
        .custom_parser(|s| s.trim().trim_end_matches('%').trim().parse::<f64>().ok().map(|v| v / 100.0))
}

/// The whole conversation as plain text, for the clipboard and the .txt export.
fn transcript_text(history: &[SubtitleBlock]) -> String {
    let mut text = String::new();
    for b in history {
        text.push_str(&format!("[{}] {}\n", b.source_lang.code(), b.source_text));
        if let Some(tr) = &b.translation_text {
            text.push_str(&format!("-> {tr}\n"));
        }
        text.push('\n');
    }
    text
}

/// Pure Float Sub Viewport — ZERO buttons, press-and-hold drag in any mode.
fn render_float_sub_viewport(ctx: &egui::Context, shared: &Arc<Mutex<SharedOverlayState>>) {
    let mut snapshot = shared.lock().unwrap().clone();

    if !snapshot.hwnd_initialized {
        let ready = platform::init_float_overlay_window(ctx, FLOAT_TITLE, snapshot.config.is_locked);
        if let Ok(mut st) = shared.lock() {
            st.hwnd_initialized = ready;
        }
        if !ready {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    } else if cfg!(target_os = "macos") {
        // AppKit and winit may touch the window after its first frame (new screen, new Space): cheap to re-check.
        platform::keep_float_on_top(FLOAT_TITLE);
    }

    if let Some((px, py)) = snapshot.pending_position.take() {
        if let Ok(mut st) = shared.lock() {
            st.pending_position = None;
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(egui::pos2(
            px as f32, py as f32,
        )));
    }

    #[cfg(not(target_os = "windows"))]
    let hold_armed = ctx.data(|d| d.get_temp::<bool>(egui::Id::new("float_sub_hold_armed"))).unwrap_or(false);
    #[cfg(target_os = "windows")]
    let hold_armed = false;
    let moving = platform::is_hold_dragging() || hold_armed;

    egui::CentralPanel::default().frame(egui::Frame::none()).show(ctx, |ui| {
        let rect = paint_float_sub(ui, &snapshot, moving);

        #[cfg(not(target_os = "windows"))]
        if hold_to_move(ctx, ui, rect, shared, snapshot.config.is_locked) != hold_armed {
            ctx.request_repaint(); // redraw the frame highlight
        }

        // Auto-fit Float Sub window height so wrapped subtitles are never clipped
        let desired_h = rect.height().ceil().clamp(52.0, 420.0);
        let current_size = ctx.input(|i| i.screen_rect().size());
        if (desired_h - current_size.y).abs() > 4.0 {
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(
                current_size.x.max(FLOAT_SUB_SIZE.0 as f32),
                desired_h,
            )));
        }
    });
}

/// Paints the float sub and returns its bounds: text over a background that alone follows the opacity setting.
fn paint_float_sub(ui: &mut egui::Ui, snapshot: &SharedOverlayState, moving: bool) -> egui::Rect {
    let config = &snapshot.config;
    let look = BlockLook {
        text_size: config.text_size,
        mode: config.mode,
        line_order: config.line_order,
        shadow: text_shadow_alpha(config.bg_opacity),
    };
    let size = config.text_size;
    let note = |ui: &mut egui::Ui, text: &str, size: f32, color| {
        ui_theme::subtitle_text(ui, text, regular(size), color, look.shadow);
    };

    let rect = float_sub_frame(float_sub_bg_alpha(config.bg_opacity))
        .show(ui, |ui| {
            // Subtitle text is not selectable: a press on the float sub moves it.
            ui.style_mut().interaction.selectable_labels = false;
            ui.set_min_width(ui.available_width());
            if let Some(warn) = &snapshot.capture_warning {
                note(ui, warn, size * 0.68, TEXT_DANGER);
            }
            if snapshot.blocks.is_empty() && snapshot.partial.is_none() {
                let status = if snapshot.is_capturing {
                    "Đang lắng nghe âm thanh hệ thống…"
                } else {
                    float_sub_idle_hint(config.is_locked)
                };
                note(ui, status, size * 0.68, FLOAT_SOURCE);
                return;
            }
            for (i, block) in snapshot.blocks.iter().enumerate() {
                if i > 0 {
                    ui.add_space(4.0);
                }
                render_block(ui, block, &look, snapshot.loading_model);
            }
            if let Some(p) = &snapshot.partial {
                if config.mode != OverlayMode::TranslationOnly {
                    note(ui, p, size * 0.65, FLOAT_PARTIAL);
                }
                // Draft translation of the sentence still being spoken.
                if let (Some(t), true) = (&snapshot.partial_translation, config.mode != OverlayMode::SourceOnly) {
                    note(ui, t, size * 0.8, FLOAT_SOURCE);
                }
            }
        })
        .response
        .rect;

    match float_sub_border(config.bg_opacity, moving, config.is_locked) {
        FloatSubBorder::Hidden => {}
        FloatSubBorder::Top(stroke) => {
            let x = egui::Rangef::new(rect.left() + FLOAT_SUB_ROUNDING, rect.right() - FLOAT_SUB_ROUNDING);
            ui.painter().hline(x, rect.top() + 0.5, stroke);
        }
        FloatSubBorder::Outline(stroke) => {
            let inset = rect.shrink(stroke.width / 2.0);
            ui.painter().rect_stroke(inset, FLOAT_SUB_ROUNDING, stroke);
        }
    }
    rect
}

/// Corner radius of the float sub's background.
const FLOAT_SUB_ROUNDING: f32 = 14.0;
/// The original sentence, and notices: dimmer than the translation, still clear over bright video.
const FLOAT_SOURCE: Color32 = Color32::from_rgb(214, 220, 232);
/// Words still being recognised.
const FLOAT_PARTIAL: Color32 = Color32::from_rgb(182, 190, 206);

/// At or below this opacity the float sub shows nothing but its text.
const BG_HIDDEN_AT: f32 = 0.01;

/// The background's alpha for an opacity setting; 0 when it is hidden.
fn float_sub_bg_alpha(bg_opacity: f32) -> u8 {
    if bg_opacity <= BG_HIDDEN_AT {
        return 0;
    }
    (bg_opacity.min(BG_OPACITY_MAX) * 255.0).round() as u8
}

/// The less background there is behind the text, the stronger its shadow.
fn text_shadow_alpha(bg_opacity: f32) -> u8 {
    egui::lerp(230.0..=90.0, bg_opacity.clamp(0.0, 1.0)).round() as u8
}

/// The float sub's background: a rounded box at the user's opacity, with no outline. The only place that opacity is
/// applied, on every platform.
fn float_sub_frame(bg_alpha: u8) -> egui::Frame {
    egui::Frame::none()
        .fill(Color32::from_rgba_unmultiplied(18, 20, 25, bg_alpha))
        .rounding(Rounding::same(FLOAT_SUB_ROUNDING))
        .inner_margin(egui::Margin::symmetric(18.0, 12.0))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FloatSubBorder {
    Hidden,
    /// Idle: a hairline along the top edge, between the rounded corners.
    Top(Stroke),
    /// Being moved: the accent all around, so its bounds show even with a hidden background.
    Outline(Stroke),
}

fn float_sub_border(bg_opacity: f32, moving: bool, locked: bool) -> FloatSubBorder {
    if moving {
        FloatSubBorder::Outline(Stroke::new(2.0_f32, ACCENT_SOFT))
    } else if float_sub_bg_alpha(bg_opacity) == 0 {
        FloatSubBorder::Hidden
    } else {
        // Fades with the background instead of floating above it.
        let strength = if locked { 24.0 } else { 52.0 } * (bg_opacity / 0.5).min(1.0);
        FloatSubBorder::Top(Stroke::new(1.0_f32, Color32::from_white_alpha(strength.round() as u8)))
    }
}

/// Hint shown on an empty float sub, matching how it moves on this platform.
fn float_sub_idle_hint(locked: bool) -> &'static str {
    if locked && cfg!(not(any(target_os = "windows", target_os = "macos"))) {
        "VoiceTrans sẵn sàng — mở khóa trong cửa sổ chính để di chuyển"
    } else {
        "VoiceTrans sẵn sàng — nhấn giữ chuột để di chuyển"
    }
}

/// macOS/Linux: the pointer over the float sub. It turns into the move pointer once a press has been held long
/// enough to move the float sub (the README's press-and-hold rule), and stays normal otherwise.
#[cfg(not(target_os = "windows"))]
fn float_sub_cursor(armed: bool) -> Option<egui::CursorIcon> {
    armed.then_some(egui::CursorIcon::Move)
}

/// What one frame of pointer input did to a press on the float sub.
#[cfg(not(target_os = "windows"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HoldStep {
    None,
    /// The press was held still for 350 ms: the float sub can move now.
    Arm,
    /// The press ended; `moved` if it had been armed.
    Release { moved: bool },
}

/// macOS/Linux press-and-hold, on the same state machine (and the same 350 ms / 6 px) as the Windows hook: a
/// quick click or a swipe does nothing; holding still for 350 ms arms the move.
#[cfg(not(target_os = "windows"))]
struct HoldToMove {
    sm: voicetrans_core::overlay::HoldDragStateMachine,
    pressed: bool,
    armed: bool,
}

#[cfg(not(target_os = "windows"))]
impl HoldToMove {
    fn new() -> Self {
        Self { sm: voicetrans_core::overlay::HoldDragStateMachine::new(350, 6.0), pressed: false, armed: false }
    }

    fn armed(&self) -> bool {
        self.armed
    }

    /// `down`: the primary button is down on the float sub; `pos`: pointer position; `now_ms`: a monotonic clock.
    fn update(&mut self, down: bool, pos: (f32, f32), now_ms: u64) -> HoldStep {
        use voicetrans_core::overlay::{HoldDragAction, HoldDragState};
        let (x, y) = (pos.0.round() as i32, pos.1.round() as i32);
        if down && !self.pressed {
            self.pressed = true;
            self.sm.on_down(x, y, 0, 0, now_ms);
            return HoldStep::None;
        }
        if down {
            if self.armed {
                return HoldStep::None;
            }
            // `is_locked = true` is the state machine's hold-required mode: moving more than 6 px before 350 ms
            // cancels the press.
            let mut action = self.sm.on_move(x, y, now_ms, true);
            if action == HoldDragAction::None && self.sm.state() == HoldDragState::Pressed {
                action = self.sm.on_tick(now_ms);
            }
            if action == HoldDragAction::BeginDrag {
                self.armed = true;
                return HoldStep::Arm;
            }
            return HoldStep::None;
        }
        if self.pressed {
            self.pressed = false;
            let moved = self.armed;
            self.armed = false;
            self.sm.on_up();
            return HoldStep::Release { moved };
        }
        HoldStep::None
    }
}

/// Per-process press-and-hold state of the float sub (there is one float sub).
#[cfg(not(target_os = "windows"))]
#[derive(Default)]
struct FloatSubMove {
    hold: Option<HoldToMove>,
    /// The OS took over the move: wait for the button to be seen up before a new press counts.
    await_release: bool,
    /// Last outer position seen, and since when it is unchanged, to save the position once the move settles.
    last_pos: Option<(egui::Pos2, f64)>,
    saved_pos: Option<egui::Pos2>,
}

/// macOS/Linux: press and hold the float sub for 350 ms, then drag to move it (README rule; Windows does the same
/// through its global mouse hook). While armed the pointer is the move pointer and the frame is highlighted; the
/// first drag after arming hands the move to the OS (`ViewportCommand::StartDrag`). The position is saved once
/// the window stops moving. Locked (click-through), the window gets no pointer events: macOS then moves it through
/// `platform::macos_hold`, and Linux after unlocking. Returns whether the move is armed.
#[cfg(not(target_os = "windows"))]
fn hold_to_move(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    rect: egui::Rect,
    shared: &Arc<Mutex<SharedOverlayState>>,
    locked: bool,
) -> bool {
    static STATE: std::sync::OnceLock<Mutex<FloatSubMove>> = std::sync::OnceLock::new();
    let mut st = STATE.get_or_init(Default::default).lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let hold = st.hold.get_or_insert_with(HoldToMove::new);
    let resp = ui.interact(rect, ui.id().with("float_sub_hold"), egui::Sense::click_and_drag());
    let (primary_down, pos, now) = ctx.input(|i| {
        (i.pointer.primary_down(), i.pointer.interact_pos(), i.time)
    });

    let mut armed = false;
    if !locked {
        let down = primary_down && (hold.pressed || resp.is_pointer_button_down_on());
        let p = pos.map(|p| (p.x, p.y)).unwrap_or_default();
        let step = if st.await_release {
            HoldStep::None
        } else {
            st.hold.as_mut().map(|h| h.update(down, p, (now * 1000.0) as u64)).unwrap_or(HoldStep::None)
        };
        let hold = st.hold.as_mut().expect("initialised above");
        if step == HoldStep::None && hold.armed() && resp.drag_delta() != egui::Vec2::ZERO {
            // Held long enough and now dragging: the OS moves the window from here on.
            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
            *hold = HoldToMove::new();
            st.await_release = true;
        }
        armed = st.hold.as_ref().is_some_and(HoldToMove::armed);
        if st.hold.as_ref().is_some_and(|h| h.pressed && !h.armed) {
            ctx.request_repaint_after(std::time::Duration::from_millis(30)); // let the 350 ms elapse
        }
    }
    if !primary_down {
        st.await_release = false;
    }
    if let Some(icon) = float_sub_cursor(armed) {
        ctx.set_cursor_icon(icon);
    }
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("float_sub_hold_armed"), armed));

    // Save the position once the window has stayed put for half a second after moving.
    if let Some(r) = ctx.input(|i| i.viewport().outer_rect) {
        platform::set_float_rect(r);
        match st.last_pos {
            Some((p, _)) if p != r.min => st.last_pos = Some((r.min, now)),
            None => {
                st.last_pos = Some((r.min, now));
                st.saved_pos = Some(r.min);
            }
            Some((p, since)) if st.saved_pos != Some(p) && now - since > 0.5 => {
                if let Ok(mut s) = shared.lock() {
                    remember_float_position(&mut s, r, platform::enumerate_monitors());
                    s.config.save();
                }
                st.saved_pos = Some(p);
            }
            _ => {}
        }
        if st.saved_pos != Some(r.min) {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }
    armed
}

/// Records where the float sub was left. `monitors` is a fresh list: against an old one, a monitor plugged in since
/// would be unknown, and the position would be saved as one on the primary monitor.
#[cfg(not(target_os = "windows"))]
fn remember_float_position(st: &mut SharedOverlayState, rect: egui::Rect, monitors: Vec<MonitorInfo>) {
    st.monitors = monitors;
    st.config.overlay_position = MonitorBounds::save_position(
        rect.min.x.round() as i32,
        rect.min.y.round() as i32,
        rect.width().round() as i32,
        rect.height().round() as i32,
        &st.monitors,
    );
}

/// Text shown where a sentence's translation will appear: the model is loading, or the sentence is queued.
fn pending_translation_text(source_lang: SourceLang, loading: Option<SourceLang>) -> &'static str {
    match loading {
        Some(SourceLang::En) if source_lang == SourceLang::En => "Đang nạp model tiếng Anh…",
        Some(SourceLang::Zh) if source_lang == SourceLang::Zh => "Đang nạp model tiếng Trung…",
        // Japanese is translated through English, so it waits for both engines.
        Some(SourceLang::Ja | SourceLang::En) if source_lang == SourceLang::Ja => "Đang nạp model tiếng Nhật…",
        _ => "Đang dịch…",
    }
}

/// How a sentence is drawn: on the float sub at the user's settings, or in the transcript.
struct BlockLook {
    text_size: f32,
    mode: OverlayMode,
    line_order: LineOrder,
    /// Text shadow strength; 0 for none.
    shadow: u8,
}

fn render_block(ui: &mut egui::Ui, block: &SubtitleBlock, look: &BlockLook, loading: Option<SourceLang>) {
    let size = look.text_size;
    if block.kind == UtteranceKind::Music {
        let color = Color32::from_rgb(205, 184, 255);
        ui.horizontal(|ui| {
            ui_theme::music_note(ui, size * 0.75, color);
            ui_theme::subtitle_text(ui, "Đang phát nhạc", regular(size * 0.72), color, look.shadow);
        });
        return;
    }

    let source = |ui: &mut egui::Ui| {
        // Badge first, then the sentence with a hanging indent.
        ui.horizontal_top(|ui| {
            let font = regular(size * 0.68);
            let line_height = ui.fonts(|f| f.row_height(&font));
            ui_theme::language_badge(ui, block.source_lang.code(), (size * 0.44).max(10.0), line_height);
            ui.vertical(|ui| {
                ui_theme::subtitle_text(ui, &block.source_text, font, FLOAT_SOURCE, look.shadow);
            });
        });
    };
    let translation = |ui: &mut egui::Ui| {
        let (text, font, color) = if let Some(tr) = &block.translation_text {
            (tr.as_str(), semibold(size), TEXT_PRIMARY)
        } else if block.failed {
            ("Lỗi dịch", regular(size * 0.8), TEXT_DANGER)
        } else {
            (pending_translation_text(block.source_lang, loading), regular(size * 0.7), FLOAT_PARTIAL)
        };
        ui_theme::subtitle_text(ui, text, font, color, look.shadow);
    };

    let show_source = look.mode != OverlayMode::TranslationOnly;
    let show_translation = look.mode != OverlayMode::SourceOnly;
    let source_first = look.line_order == LineOrder::SourceTop;
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        if show_source && source_first {
            source(ui);
        }
        if show_translation {
            translation(ui);
        }
        if show_source && !source_first {
            source(ui);
        }
    });
}

#[allow(dead_code)]
fn _keep_bilingual_lines_referenced() {
    let _ = BilingualLines::blocks(&[], 2);
}

#[cfg(all(test, not(target_os = "windows")))]
mod hold_to_move_tests {
    use super::*;

    #[test]
    fn holding_still_arms_the_move_after_350_ms() {
        let mut h = HoldToMove::new();
        assert_eq!(h.update(true, (100.0, 50.0), 0), HoldStep::None);
        assert_eq!(h.update(true, (101.0, 51.0), 200), HoldStep::None);
        assert!(!h.armed());
        assert_eq!(h.update(true, (101.0, 51.0), 350), HoldStep::Arm);
        assert!(h.armed());
        assert_eq!(float_sub_cursor(h.armed()), Some(egui::CursorIcon::Move));
        assert_eq!(h.update(true, (140.0, 80.0), 400), HoldStep::None, "armed: the OS moves the window now");
        assert_eq!(h.update(false, (140.0, 80.0), 900), HoldStep::Release { moved: true });
        assert!(!h.armed());
    }

    #[test]
    fn moving_before_the_hold_completes_never_moves() {
        let mut h = HoldToMove::new();
        h.update(true, (100.0, 50.0), 0);
        h.update(true, (120.0, 50.0), 100); // swiped 20 px before 350 ms
        assert_eq!(h.update(true, (120.0, 50.0), 500), HoldStep::None);
        assert!(!h.armed());
        assert_eq!(float_sub_cursor(h.armed()), None);
        assert_eq!(h.update(false, (120.0, 50.0), 600), HoldStep::Release { moved: false });
    }

    #[test]
    fn a_quick_click_does_nothing() {
        let mut h = HoldToMove::new();
        h.update(true, (10.0, 10.0), 0);
        assert_eq!(h.update(false, (10.0, 10.0), 120), HoldStep::Release { moved: false });
        assert!(!h.armed());
    }

    #[test]
    fn idle_hint_matches_how_the_float_sub_moves() {
        assert_eq!(float_sub_idle_hint(false), "VoiceTrans sẵn sàng — nhấn giữ chuột để di chuyển");
        #[cfg(target_os = "macos")]
        assert_eq!(float_sub_idle_hint(true), float_sub_idle_hint(false), "press-and-hold works locked too");
    }

}

#[cfg(test)]
mod float_sub_look_tests {
    use super::*;
    use egui::epaint::{ClippedShape, Shape};

    /// Everything the float sub paints for a demo sentence.
    fn painted(bg_opacity: f32, moving: bool) -> (Vec<ClippedShape>, egui::Rect) {
        let ctx = egui::Context::default();
        ui_theme::install_fonts(&ctx, Vec::new());
        ui_theme::apply_theme(&ctx);
        let mut st = tests::state();
        st.config.bg_opacity = bg_opacity;
        st.apply_pipeline_event(tests::utterance(1, "source"));
        st.apply_pipeline_event(tests::translated(1, "Bản dịch"));
        let mut rect = egui::Rect::NOTHING;
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().frame(egui::Frame::none()).show(ctx, |ui| {
                rect = paint_float_sub(ui, &st, moving);
            });
        });
        (out.shapes, rect)
    }

    /// Visible fills, outlines and lines; not the text or the language badge.
    fn visible_chrome(shapes: &[ClippedShape], bounds: egui::Rect) -> Vec<&Shape> {
        shapes
            .iter()
            .map(|s| &s.shape)
            .filter(|s| match s {
                Shape::Rect(r) => {
                    r.rect.width() > bounds.width() * 0.9
                        && (r.fill.a() > 0 || (r.stroke.width > 0.0 && r.stroke.color.a() > 0))
                }
                Shape::LineSegment { .. } | Shape::Path(_) => true,
                _ => false,
            })
            .collect()
    }

    fn text_colors(shapes: &[ClippedShape]) -> Vec<Color32> {
        let color = |s: &ClippedShape| match &s.shape {
            Shape::Text(t) => Some(t.override_text_color.unwrap_or(t.galley.job.sections[0].format.color)),
            _ => None,
        };
        shapes.iter().filter_map(color).collect()
    }

    #[test]
    fn zero_opacity_hides_the_fill_and_the_idle_border() {
        for opacity in [0.0, 0.01] {
            assert_eq!(float_sub_bg_alpha(opacity), 0);
            for locked in [false, true] {
                assert_eq!(float_sub_border(opacity, false, locked), FloatSubBorder::Hidden);
            }
            let (shapes, rect) = painted(opacity, false);
            assert!(visible_chrome(&shapes, rect).is_empty(), "only text may be painted at {opacity}");
            assert!(text_colors(&shapes).contains(&TEXT_PRIMARY));
        }
        assert_eq!(float_sub_frame(0).fill, Color32::TRANSPARENT);
    }

    #[test]
    fn moving_shows_the_bounds_even_with_a_hidden_background() {
        let (shapes, rect) = painted(0.0, true);
        let chrome = visible_chrome(&shapes, rect);
        assert_eq!(chrome.len(), 1);
        let Shape::Rect(outline) = chrome[0] else { panic!("expected an outline, got {:?}", chrome[0]) };
        assert_eq!((outline.fill, outline.stroke.color), (Color32::TRANSPARENT, ACCENT_SOFT));
        assert_eq!(outline.stroke.width, 2.0);
        assert!(rect.contains_rect(outline.visual_bounding_rect()), "inside the window, so it is not clipped");
    }

    #[test]
    fn opacity_changes_only_the_background_never_the_text() {
        assert_eq!(float_sub_bg_alpha(0.5), 128);
        assert_eq!(float_sub_bg_alpha(0.95), 242);
        assert_eq!(float_sub_bg_alpha(5.0), 242, "never above 95 %");
        for alpha in [1, 128, 242] {
            assert_eq!(float_sub_frame(alpha).fill.a(), alpha);
        }
        for opacity in [0.0, 0.3, 0.95] {
            let (shapes, _) = painted(opacity, false);
            let colors = text_colors(&shapes);
            assert!(colors.contains(&TEXT_PRIMARY) && colors.contains(&FLOAT_SOURCE), "opaque text at {opacity}");
            assert!(colors.iter().any(|c| c.r() == 0 && c.a() > 0 && c.a() < 255), "with a shadow at {opacity}");
        }
        assert!(text_shadow_alpha(0.0) > text_shadow_alpha(0.95));
    }

    #[test]
    fn the_idle_float_sub_has_no_outline_only_a_faint_top_border() {
        assert_eq!(float_sub_frame(128).stroke, Stroke::NONE);
        let FloatSubBorder::Top(open) = float_sub_border(0.55, false, false) else { panic!() };
        let FloatSubBorder::Top(locked) = float_sub_border(0.55, false, true) else { panic!() };
        let FloatSubBorder::Top(faint) = float_sub_border(0.1, false, false) else { panic!() };
        assert_eq!(open.width, 1.0);
        assert!(open.color.a() > locked.color.a() && open.color.a() > faint.color.a());
    }

    #[test]
    fn every_window_is_cleared_to_transparent_so_the_opacity_slider_decides() {
        assert_eq!(viewport_clear_color(), [0.0; 4]);
    }
}

#[cfg(test)]
mod main_window_tests {
    use super::*;

    pub fn app(history: bool) -> VoiceTransApp {
        let app = VoiceTransApp {
            shared: Arc::new(Mutex::new(tests::state())),
            engine_state: Arc::new(Mutex::new(EngineState::Ready)),
            models_dir: std::path::PathBuf::from("/nonexistent/models"),
            is_capturing_flag: Arc::new(AtomicBool::new(false)),
            noise_suppression: Arc::new(AtomicBool::new(true)),
            audio_rx: None,
            pipeline_audio_tx: None,
            pipeline_event_rx: None,
            capture_handle: None,
            pipeline_handle: None,
            tray: None,
            main_visible: true,
            settings_open: false,
            settings_requested: false,
            float_window: FloatWindow::None,
            export_notice: None,
            cache_stats: CacheStats::default(),
            cache_measured_downloading: false,
            cache_notice: None,
            packs: Vec::new(),
            pack_notice: None,
            last_download: Vec::new(),
            float_viewport_id: float_viewport_id(),
        };
        app.shared.lock().unwrap().is_capturing = false;
        if history {
            app.load_demo_blocks();
        }
        app
    }

    /// A frame's texts with their places, and when the window wants to be drawn again.
    #[derive(Clone)]
    struct Drawn {
        texts: Vec<(String, egui::Rect)>,
        repaint_delay: std::time::Duration,
        screen: egui::Rect,
    }

    impl Drawn {
        fn new(out: &egui::FullOutput, id: ViewportId, screen: egui::Rect) -> Self {
            let text = |s: &egui::epaint::ClippedShape| match &s.shape {
                egui::Shape::Text(t) => Some((t.galley.text().to_owned(), t.visual_bounding_rect())),
                _ => None,
            };
            Self {
                texts: out.shapes.iter().filter_map(text).collect(),
                repaint_delay: out.viewport_output[&id].repaint_delay,
                screen,
            }
        }

        fn find(&self, text: &str) -> Option<egui::Rect> {
            self.texts.iter().find(|(t, _)| t == text).map(|(_, r)| *r)
        }

        /// No text runs out of the sides or over another.
        fn assert_fits(&self) {
            for (i, (a, ra)) in self.texts.iter().enumerate() {
                assert!(ra.left() >= 0.0 && ra.right() <= self.screen.width(), "{a} at {ra:?}");
                for (b, rb) in &self.texts[i + 1..] {
                    assert!(!ra.shrink(1.0).intersects(rb.shrink(1.0)), "{a} {ra:?} overlaps {b} {rb:?}");
                }
            }
        }
    }

    /// Stands in for eframe: draws the main window and, nested in it as eframe does, the Settings window.
    struct Windows {
        ctx: egui::Context,
        time: f64,
        main_size: egui::Vec2,
        settings: std::rc::Rc<std::cell::RefCell<SettingsWindow>>,
    }

    #[derive(Default)]
    struct SettingsWindow {
        size: egui::Vec2,
        close: bool,
        drawn: Option<Drawn>,
        commands: Vec<egui::ViewportCommand>,
        title: Option<String>,
    }

    fn input(id: ViewportId, size: egui::Vec2, time: f64, close: bool, events: Vec<egui::Event>) -> egui::RawInput {
        let info = egui::ViewportInfo {
            events: if close { vec![egui::ViewportEvent::Close] } else { Vec::new() },
            ..Default::default()
        };
        egui::RawInput {
            viewport_id: id,
            viewports: std::iter::once((id, info)).collect(),
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            time: Some(time),
            events,
            ..Default::default()
        }
    }

    impl Windows {
        fn new(main_size: [f32; 2], settings_size: [f32; 2]) -> Self {
            let ctx = egui::Context::default();
            ctx.set_embed_viewports(false);
            ui_theme::install_fonts(&ctx, Vec::new());
            ui_theme::apply_theme(&ctx);
            let settings = std::rc::Rc::new(std::cell::RefCell::new(SettingsWindow {
                size: settings_size.into(),
                ..Default::default()
            }));
            let window = settings.clone();
            egui::Context::set_immediate_viewport_renderer(move |ctx, mut viewport| {
                let id = viewport.ids.this;
                assert_eq!(id, settings_viewport_id());
                let (size, close) = {
                    let mut w = window.borrow_mut();
                    (w.size, std::mem::take(&mut w.close))
                };
                let time = ctx.input(|i| i.time);
                let out = ctx.run(input(id, size, time, close, Vec::new()), |ctx| (viewport.viewport_ui_cb)(ctx));
                let mut w = window.borrow_mut();
                w.drawn = Some(Drawn::new(&out, id, egui::Rect::from_min_size(egui::Pos2::ZERO, size)));
                w.title = viewport.builder.title.clone();
            });
            Self { ctx, time: 0.0, main_size: main_size.into(), settings }
        }

        /// Draws one frame. Returns the main window and, if it is open, the Settings window.
        fn frame(&mut self, app: &mut VoiceTransApp, events: Vec<egui::Event>) -> (Drawn, Option<Drawn>) {
            self.time += 0.1;
            self.settings.borrow_mut().drawn = None;
            let id = ViewportId::ROOT;
            let out = self.ctx.run(input(id, self.main_size, self.time, false, events), |ctx| app.draw_windows(ctx));
            // egui hands over the commands of nested windows with the main window's.
            if let Some(settings) = out.viewport_output.get(&settings_viewport_id()) {
                self.settings.borrow_mut().commands.extend(settings.commands.iter().cloned());
            }
            let main = Drawn::new(&out, id, egui::Rect::from_min_size(egui::Pos2::ZERO, self.main_size));
            (main, self.settings.borrow().drawn.clone())
        }

        fn settle(&mut self, app: &mut VoiceTransApp) -> (Drawn, Option<Drawn>) {
            for _ in 0..19 {
                self.frame(app, Vec::new());
            }
            self.frame(app, Vec::new())
        }

        fn click_main(&mut self, app: &mut VoiceTransApp, label: &str) {
            self.frame(app, Vec::new());
            let pos = self.frame(app, Vec::new()).0.find(label).expect(label).center();
            let press = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            self.frame(app, vec![egui::Event::PointerMoved(pos), press(true)]);
            self.frame(app, vec![press(false)]);
        }
    }

    const MAIN_SIZE: [f32; 2] = [600.0, 640.0];
    const MAIN_MIN_SIZE: [f32; 2] = [520.0, 480.0];

    #[test]
    fn the_settings_button_opens_a_separate_window_and_closing_it_keeps_the_app() {
        let mut app = app(true);
        let mut windows = Windows::new(MAIN_SIZE, SETTINGS_SIZE);
        assert!(windows.frame(&mut app, Vec::new()).1.is_none(), "closed at start");

        for _ in 0..2 {
            windows.click_main(&mut app, "Cài đặt");
            assert!(app.settings_open);
            let (main, settings) = windows.frame(&mut app, Vec::new());
            let settings = settings.expect("a second window");
            assert!(settings.find("Độ đậm nền").is_some());
            assert!(main.find("Độ đậm nền").is_none(), "settings are not in the main window");
            assert_eq!(windows.settings.borrow().title.as_deref(), Some("VoiceTrans VI — Cài đặt"));

            windows.settings.borrow_mut().close = true;
            windows.frame(&mut app, Vec::new());
            assert!(!app.settings_open && app.main_visible);
            let (main, settings) = windows.frame(&mut app, Vec::new());
            assert!(settings.is_none());
            assert!(main.find("Bắt đầu thu âm").is_some(), "the main window stays");
        }
    }

    #[test]
    fn opening_settings_again_brings_the_open_window_to_the_front() {
        let mut app = app(false);
        let mut windows = Windows::new(MAIN_SIZE, SETTINGS_SIZE);
        windows.click_main(&mut app, "Cài đặt");
        windows.settle(&mut app);
        windows.settings.borrow_mut().commands.clear();
        windows.click_main(&mut app, "Cài đặt");
        windows.frame(&mut app, Vec::new());
        assert!(app.settings_open);
        assert!(windows.settings.borrow().commands.contains(&egui::ViewportCommand::Focus));
    }

    #[test]
    fn the_tray_opens_settings_after_the_main_window_and_hiding_closes_both() {
        let mut app = app(false);
        let ctx = egui::Context::default();
        app.open_settings(&ctx);
        app.hide_to_tray(&ctx);
        assert!(!app.main_visible && !app.settings_open);

        app.open_settings_from_tray(&ctx);
        assert!(app.main_visible && app.settings_requested);
        assert!(!app.settings_open, "opened on the next frame, or the main window would cover it");
    }

    #[test]
    fn idle_windows_ask_for_no_repaint() {
        for settings_open in [false, true] {
            let mut app = app(true);
            app.settings_open = settings_open;
            let (main, settings) = Windows::new(MAIN_SIZE, SETTINGS_SIZE).settle(&mut app);
            assert_eq!(main.repaint_delay, std::time::Duration::MAX, "main, settings open: {settings_open}");
            assert_eq!(settings.is_some(), settings_open);
            if let Some(settings) = settings {
                assert_eq!(settings.repaint_delay, std::time::Duration::MAX, "settings");
            }
        }
    }

    #[test]
    fn both_windows_fit_at_their_default_and_smallest_sizes() {
        // Rows scrolled out of view are not painted: the tall window shows all of them, at the smallest width.
        let every_row = [SETTINGS_MIN_SIZE[0], 1600.0];
        for (main_size, settings_size) in
            [(MAIN_SIZE, SETTINGS_SIZE), (MAIN_MIN_SIZE, SETTINGS_MIN_SIZE), (MAIN_MIN_SIZE, every_row)]
        {
            for (locked, capturing) in [(false, false), (true, false), (true, true)] {
                let mut app = app(false);
                app.settings_open = true;
                {
                    let mut st = app.shared.lock().unwrap();
                    st.config.is_locked = locked;
                    st.is_capturing = capturing;
                }
                let (main, settings) = Windows::new(main_size, settings_size).settle(&mut app);
                main.assert_fits();
                let settings = settings.expect("settings window");
                settings.assert_fits();
                if settings_size == every_row {
                    for row in ["Nội dung", "Đặt lại vị trí", "Kiểm tra lại", "Lọc nhiễu & tách tạp âm", CLEAR_ALL, "Ứng dụng"] {
                        assert!(settings.find(row).is_some(), "{row} is missing");
                    }
                    // The float sub changes monitor by being dragged there, not from Settings.
                    for row in ["Màn hình", "Đưa Float Sub đến đây", "Quét lại"] {
                        assert!(settings.find(row).is_none(), "{row} is back");
                    }
                }
                let bottom = main.texts.iter().map(|(_, r)| r.bottom()).fold(0.0, f32::max);
                assert!(bottom <= main_size[1], "main window content ends at {bottom}");
            }
        }
    }

    #[test]
    fn all_four_source_modes_fit_on_one_line_whichever_is_selected() {
        const LABELS: [&str; 4] = ["Tự động", "Anh", "Trung", "Nhật"];
        for size in [MAIN_SIZE, MAIN_MIN_SIZE] {
            for mode in [SourceMode::Auto, SourceMode::En, SourceMode::Zh, SourceMode::Ja] {
                let mut app = app(false);
                app.shared.lock().unwrap().config.source_mode = mode;
                let (main, _) = Windows::new(size, SETTINGS_SIZE).settle(&mut app);
                main.assert_fits();
                let find = |text: &str| main.find(text).unwrap_or_else(|| panic!("{text} is missing at {size:?}"));

                // Title and hint stay on one line, left of the segments, which keep the window's margin.
                let title = find("Ngôn ngữ nguồn");
                let hint = find("Dịch sang tiếng Việt.");
                assert!(title.height() < 20.0 && hint.height() < 20.0, "wrapped: {title:?} {hint:?}");
                let mut left = title.right().max(hint.right());
                for label in LABELS {
                    let rect = find(label);
                    assert!(rect.left() > left, "{label} {rect:?} starts before {left} at {size:?}");
                    left = rect.right();
                }
                assert!(left <= size[0] - WINDOW_MARGIN, "segments end at {left} at {size:?}");
            }
        }
    }

    #[test]
    fn the_noise_switch_reaches_the_settings_and_the_running_pipeline() {
        let app = app(false);
        let state = || (app.shared.lock().unwrap().config.noise_suppression, app.noise_suppression.load(Ordering::Relaxed));
        assert_eq!(state(), (true, true));
        for on in [false, true] {
            app.set_noise_suppression(on);
            assert_eq!(state(), (on, on));
        }
    }

    #[test]
    fn resetting_the_position_forgets_the_saved_one_and_shows_the_float_sub() {
        let app = app(false);
        app.shared.lock().unwrap().float_visible = false;
        app.shared.lock().unwrap().hwnd_initialized = true;
        app.reset_float_position();
        let st = app.shared.lock().unwrap();
        assert!(st.float_visible && !st.hwnd_initialized && st.pending_position.is_some());
        assert_eq!(st.config.overlay_position, None);
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn float_sub_dragged_to_a_monitor_plugged_in_later_stays_there() {
        let monitor = |id: &str, left, top, is_primary| MonitorInfo {
            id: id.into(),
            name: id.into(),
            work_area: voicetrans_core::overlay::MonitorRect { left, top, right: left + 1920, bottom: top + 1080 },
            dpi: 96,
            is_primary,
        };
        let primary = monitor("1", 0, 0, true);
        // Right of, left of and above the primary: coordinates go negative there.
        for (left, top) in [(1920, 0), (-1920, 0), (0, -1080)] {
            let mut st = super::tests::state();
            st.monitors = vec![primary.clone()]; // as listed at launch
            let corner = egui::pos2(left as f32 + 300.0, top as f32 + 700.0);
            let size = egui::vec2(FLOAT_SUB_SIZE.0 as f32, FLOAT_SUB_SIZE.1 as f32);
            let now = vec![primary.clone(), monitor("2", left, top, false)];
            remember_float_position(&mut st, egui::Rect::from_min_size(corner, size), now);

            let saved = st.config.overlay_position.as_ref();
            assert_eq!(saved.map(|p| p.monitor_id.as_str()), Some("2"));
            let (x, y) = MonitorBounds::resolve_position(saved, &st.monitors, FLOAT_SUB_SIZE.0, FLOAT_SUB_SIZE.1);
            assert!((x - left - 300).abs() <= 1 && (y - top - 700).abs() <= 1, "restored at {x}, {y}");
        }
    }

    const CLEAR_TEMP: &str = "Dọn dẹp cache tạm";
    const CLEAR_ALL: &str = "Xóa toàn bộ";

    fn app_with_models(name: &str) -> VoiceTransApp {
        let dir = std::env::temp_dir().join(format!("voicetrans-ui-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("nmt")).unwrap();
        std::fs::write(dir.join("nmt/model.onnx"), vec![0u8; 2_500_000]).unwrap();
        std::fs::write(dir.join("nmt/model.tmp"), vec![0u8; 500_000]).unwrap();
        let mut app = app(false);
        app.models_dir = dir;
        app.measure_cache();
        app
    }

    /// Draws the model and storage cards in the window's width, and returns every text with its place.
    fn storage_card(app: &mut VoiceTransApp, ctx: &egui::Context, events: Vec<egui::Event>) -> Vec<(String, egui::Rect)> {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(560.0, 800.0))),
            events,
            ..Default::default()
        };
        let out = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_models_card(ui);
                app.render_storage_card(ui);
            });
        });
        out.shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) => Some((t.galley.text().to_owned(), t.visual_bounding_rect())),
                _ => None,
            })
            .collect()
    }

    /// Clicks `label` and returns the texts on the card afterwards.
    fn click(app: &mut VoiceTransApp, label: &str) -> Vec<String> {
        click_nth(app, label, 0)
    }

    /// Clicks the `n`th `label` from the top.
    fn click_nth(app: &mut VoiceTransApp, label: &str, n: usize) -> Vec<String> {
        let ctx = egui::Context::default();
        ui_theme::install_fonts(&ctx, Vec::new());
        ui_theme::apply_theme(&ctx);
        storage_card(app, &ctx, Vec::new());
        let texts = storage_card(app, &ctx, Vec::new());
        let pos = texts.iter().filter(|(t, _)| t == label).nth(n).expect(label).1.center();
        let press = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        storage_card(app, &ctx, vec![egui::Event::PointerMoved(pos), press(true)]);
        storage_card(app, &ctx, vec![press(false)]);
        storage_card(app, &ctx, Vec::new()).into_iter().map(|(t, _)| t).collect()
    }

    const PACK_DIRS: [&str; 4] = ["asr-sv", "nmt/envit5", "nmt/hachimi-zh-vi", "nmt/opus-mt-ja-en"];

    /// A models folder with the engine and every model, 1 MB per pack, whose catalog points at a closed port.
    fn app_with_packs(name: &str) -> VoiceTransApp {
        let mut app = app_with_models(name);
        let dir = app.models_dir.clone();
        std::fs::remove_dir_all(dir.join("nmt")).unwrap();
        let write = |rel: &str, size: usize| {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, vec![0u8; size]).unwrap();
        };
        for lib in [model_manager::ort_lib_filename(), model_manager::sherpa_c_api_filename()] {
            write(lib, 1);
        }
        for rel in [model_manager::ASR_TOKENS, "vad/silero_vad.onnx"] {
            write(rel, 0);
        }
        write(model_manager::ASR_MODEL, 1_000_000);
        let entry = |dir: &str| {
            let dest = format!("{dir}/m.onnx");
            write(&dest, 1_000_000);
            format!(r#"{{"id":"{dest}","url":"http://127.0.0.1:1/m","sha256":"00","dest":"{dest}","size":2000000}}"#)
        };
        let nmt = PACK_DIRS[1..].iter().map(|d| entry(d)).collect::<Vec<_>>().join(",");
        std::fs::write(dir.join("models.json"), format!(r#"{{"files":[],"nmt":[{nmt}]}}"#)).unwrap();
        app.measure_cache();
        app
    }

    fn set_downloading(app: &VoiceTransApp) {
        *app.engine_state.lock().unwrap() = EngineState::Downloading { progress: 0.5, detail: "Đang tải nmt.envit5.encoder_model.onnx (42%)...".into() };
    }

    fn wait_for_download(app: &VoiceTransApp) {
        for _ in 0..1000 {
            if !app.is_downloading() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the download did not end");
    }

    #[test]
    fn deleting_one_model_keeps_the_others_and_the_session_startable() {
        let mut app = app_with_packs("delete-one");
        let texts = click_nth(&mut app, "Xóa", 3); // ja-en; the source language is Chinese
        assert!(texts.iter().any(|t| t == "Đã giải phóng 1.0 MB."), "{texts:?}");
        assert!(texts.iter().any(|t| t.starts_with("Chưa tải")), "{texts:?}");
        assert_eq!(PACK_DIRS.map(|d| app.models_dir.join(d).exists()), [true, true, true, false]);
        assert_eq!(texts.iter().filter(|t| *t == "Tải").count(), 1);
        assert_eq!(texts.iter().filter(|t| *t == "Tải lại").count(), 3);
        assert_eq!(*app.engine_state.lock().unwrap(), EngineState::Ready);
        assert!(app.ready_to_capture());

        click_nth(&mut app, "Xóa", 2); // zh-vi, which is needed
        assert!(matches!(*app.engine_state.lock().unwrap(), EngineState::Missing(_)));
        app.set_source_mode(SourceMode::En);
        assert_eq!(*app.engine_state.lock().unwrap(), EngineState::Ready, "English does not need it");
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn a_failed_redownload_from_settings_keeps_the_model_and_the_session_startable() {
        let mut app = app_with_packs("redownload");
        click_nth(&mut app, "Tải lại", 1);
        wait_for_download(&app);
        assert!(matches!(*app.engine_state.lock().unwrap(), EngineState::Error(_)));
        assert!(app.models_dir.join("nmt/envit5/m.onnx").exists());
        assert_eq!(app.last_download, [ModelPackId::NmtEnVi], "for the retry button");
        assert!(app.ready_to_capture(), "every needed file is still there");
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn starting_without_a_needed_model_downloads_just_that_one() {
        let mut app = app_with_packs("needed");
        for dir in [PACK_DIRS[2], PACK_DIRS[3]] {
            std::fs::remove_dir_all(app.models_dir.join(dir)).unwrap();
        }
        assert!(!app.ready_to_capture());
        assert_eq!(app.last_download, [ModelPackId::NmtZhVi]);
        wait_for_download(&app);
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn starting_during_a_download_leaves_the_download_alone() {
        let mut app = app_with_packs("start-busy");
        std::fs::remove_dir_all(app.models_dir.join(PACK_DIRS[2])).unwrap();
        set_downloading(&app);
        assert!(!app.ready_to_capture());
        assert!(app.is_downloading() && app.last_download.is_empty());
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn model_buttons_do_nothing_while_the_files_are_in_use() {
        let mut app = app_with_packs("pack-busy");
        std::fs::remove_dir_all(app.models_dir.join(PACK_DIRS[3])).unwrap();
        app.measure_cache();
        for downloading in [false, true] {
            app.is_capturing_flag.store(!downloading, Ordering::SeqCst);
            if downloading {
                set_downloading(&app);
                click(&mut app, "Tải");
                app.download_pack(ModelPackId::NmtJaEn);
            }
            for n in 0..3 {
                click_nth(&mut app, "Xóa", n);
                click_nth(&mut app, "Tải lại", n);
            }
            app.delete_pack(ModelPackId::NmtEnVi);
            app.redownload_pack(ModelPackId::NmtEnVi);
            assert_eq!(app.is_downloading(), downloading);
            assert!(PACK_DIRS[..3].iter().all(|d| app.models_dir.join(d).exists()));
            assert!(app.last_download.is_empty() && app.pack_notice.is_none());
        }
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn a_missing_model_can_be_downloaded_while_capturing() {
        let mut app = app_with_packs("download-live");
        std::fs::remove_dir_all(app.models_dir.join(PACK_DIRS[3])).unwrap();
        app.measure_cache();
        app.is_capturing_flag.store(true, Ordering::SeqCst);
        click(&mut app, "Tải");
        assert_eq!(app.last_download, [ModelPackId::NmtJaEn]);
        wait_for_download(&app);
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn a_finished_download_of_one_model_still_reports_the_needed_ones() {
        let mut app = app_with_packs("finished");
        std::fs::remove_dir_all(app.models_dir.join(PACK_DIRS[2])).unwrap();
        set_downloading(&app);
        app.sync_download_state();
        *app.engine_state.lock().unwrap() = EngineState::Ready; // the ja-en download ended well
        app.sync_download_state();
        assert!(matches!(*app.engine_state.lock().unwrap(), EngineState::Missing(_)));
        assert!(!app.packs[2].installed, "the list is measured again");
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn the_model_list_fits_the_settings_window_in_every_state() {
        // Tall enough to show every row; then the real sizes.
        let sizes = [[SETTINGS_SIZE[0], 1600.0], [SETTINGS_MIN_SIZE[0], 1600.0], SETTINGS_SIZE, SETTINGS_MIN_SIZE];
        for size in sizes {
            for installed in [true, false] {
                for (capturing, downloading) in [(false, false), (true, false), (false, true)] {
                    let mut app = app_with_packs("list-fit");
                    if !installed {
                        for dir in PACK_DIRS {
                            std::fs::remove_dir_all(app.models_dir.join(dir)).unwrap();
                        }
                    }
                    app.settings_open = true;
                    app.is_capturing_flag.store(capturing, Ordering::SeqCst);
                    if downloading {
                        set_downloading(&app);
                    }
                    app.pack_notice = Some(Ok("Đã giải phóng 142.7 MB.".into()));
                    app.measure_cache();
                    let (_, settings) = Windows::new(MAIN_SIZE, size).settle(&mut app);
                    let settings = settings.expect("settings window");
                    settings.assert_fits();
                    std::fs::remove_dir_all(&app.models_dir).unwrap();
                    if size[1] < 1000.0 {
                        continue;
                    }
                    let count = |text: &str| settings.texts.iter().filter(|(t, _)| t == text).count();
                    assert_eq!(count("int8"), 4);
                    let buttons = if installed { (4, 4, 0) } else { (0, 0, 4) };
                    assert_eq!((count("Xóa"), count("Tải lại"), count("Tải")), buttons);
                    assert!(settings.find("Mô hình đã lượng tử hóa (int8)").is_some());
                    let right = size[0] - WINDOW_MARGIN;
                    for pack in ModelPackId::ALL {
                        let name = settings.find(pack.name()).unwrap_or_else(|| panic!("{pack:?} is missing"));
                        assert!(name.height() < 20.0, "{pack:?} wraps: {name:?}");
                    }
                    for (text, rect) in &settings.texts {
                        assert!(rect.right() <= right, "{text} runs into the margin: {rect:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn clearing_temp_files_keeps_the_models() {
        let mut app = app_with_models("temp");
        let texts = click(&mut app, CLEAR_TEMP);
        assert!(texts.iter().any(|t| t == "Đã giải phóng 0.5 MB."), "{texts:?}");
        assert!(texts.iter().any(|t| t == "File tạm: 0 MB"), "{texts:?}");
        assert!(texts.iter().any(|t| t == "Dung lượng mô hình: 2.5 MB"), "{texts:?}");
        assert!(app.models_dir.join("nmt/model.onnx").exists());
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn clearing_everything_asks_for_the_download_again() {
        let mut app = app_with_models("all");
        let texts = click(&mut app, CLEAR_ALL);
        assert!(texts.iter().any(|t| t == "Đã giải phóng 3.0 MB."), "{texts:?}");
        assert!(!app.models_dir.join("nmt").exists());
        assert!(matches!(*app.engine_state.lock().unwrap(), EngineState::Missing(_)));
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn files_in_use_cannot_be_cleared() {
        let mut app = app_with_models("busy");
        let tmp = app.models_dir.join("nmt/model.tmp");
        let model = app.models_dir.join("nmt/model.onnx");

        app.is_capturing_flag.store(true, Ordering::SeqCst);
        click(&mut app, CLEAR_ALL);
        app.clear_cache(CacheScope::All);
        assert!(model.exists() && tmp.exists());

        app.is_capturing_flag.store(false, Ordering::SeqCst);
        *app.engine_state.lock().unwrap() = EngineState::Downloading { progress: 0.5, detail: String::new() };
        for (label, scope) in [(CLEAR_TEMP, CacheScope::Temp), (CLEAR_ALL, CacheScope::All)] {
            click(&mut app, label);
            app.clear_cache(scope);
        }
        assert!(model.exists() && tmp.exists());
        assert!(app.cache_notice.is_none());
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }

    #[test]
    fn the_storage_card_fits_the_window() {
        let mut app = app_with_models("fit");
        let ctx = egui::Context::default();
        ui_theme::install_fonts(&ctx, Vec::new());
        ui_theme::apply_theme(&ctx);
        storage_card(&mut app, &ctx, Vec::new());
        let texts = storage_card(&mut app, &ctx, Vec::new());
        for (i, (a, ra)) in texts.iter().enumerate() {
            assert!(ra.left() >= 0.0 && ra.right() <= 560.0, "{a} at {ra:?}");
            for (b, rb) in &texts[i + 1..] {
                assert!(!ra.shrink(1.0).intersects(rb.shrink(1.0)), "{a} {ra:?} overlaps {b} {rb:?}");
            }
            if let Some((_, title)) = texts.iter().find(|(t, _)| t.starts_with("File tạm")) {
                if a == CLEAR_TEMP {
                    assert!((ra.center().y - title.bottom()).abs() < 12.0, "button {ra:?} off its row {title:?}");
                }
            }
        }
        std::fs::remove_dir_all(&app.models_dir).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voicetrans_core::session::Utterance;

    pub(super) fn state() -> SharedOverlayState {
        SharedOverlayState {
            config: AppConfig::default(),
            blocks: Vec::new(),
            history: Vec::new(),
            partial: None,
            loading_model: None,
            capture_warning: None,
            float_visible: true,
            is_capturing: true,
            audio_level: 0.0,
            audio_db: -120.0,
            monitors: Vec::new(),
            pending_position: None,
            hwnd_initialized: false,
            partial_translation: None,
        }
    }

    pub(super) fn utterance(id: i64, text: &str) -> PipelineEvent {
        PipelineEvent::Utterance(Utterance {
            id,
            kind: UtteranceKind::Speech,
            source: text.into(),
            source_lang: SourceLang::Zh,
            target_lang: "vi".into(),
            translation: None,
            translation_failed: false,
            timestamp_ms: 0,
            end_ms: 0,
        })
    }

    pub(super) fn translated(id: i64, text: &str) -> PipelineEvent {
        PipelineEvent::Translated {
            id,
            result: Ok(text.into()),
        }
    }

    #[test]
    fn stop_resolves_pending_rows_and_keeps_translated_ones() {
        let mut st = state();
        st.apply_pipeline_event(utterance(10, "一"));
        st.apply_pipeline_event(utterance(11, "二"));
        st.apply_pipeline_event(utterance(12, "三"));
        st.apply_pipeline_event(translated(10, "một"));
        st.apply_pipeline_event(PipelineEvent::LoadingModel(Some(SourceLang::Zh)));

        st.on_session_stopped();

        assert!(!st.is_capturing);
        assert_eq!(st.loading_model, None);
        let row = |id| st.history.iter().find(|b| b.id == id).unwrap();
        assert_eq!(row(10).translation_text.as_deref(), Some("một"));
        assert!(!row(10).failed);
        assert!(row(11).failed && row(12).failed, "pending rows must not wait forever");
        assert!(st.blocks.iter().all(|b| b.translation_text.is_some() || b.failed));
    }

    #[test]
    fn draft_translation_follows_the_sentence_being_spoken() {
        let mut st = state();
        // A draft without a partial on screen (late, from a finished sentence) is not shown.
        st.apply_pipeline_event(PipelineEvent::DraftTranslated("muộn".into()));
        assert_eq!(st.partial_translation, None);

        st.apply_pipeline_event(PipelineEvent::Partial("今天天气".into()));
        st.apply_pipeline_event(PipelineEvent::DraftTranslated("Hôm nay trời".into()));
        assert_eq!(st.partial_translation.as_deref(), Some("Hôm nay trời"));

        // The finished sentence replaces the draft.
        st.apply_pipeline_event(utterance(1, "今天天气很好"));
        assert_eq!(st.partial, None);
        assert_eq!(st.partial_translation, None);

        st.apply_pipeline_event(PipelineEvent::Partial("明天".into()));
        st.apply_pipeline_event(PipelineEvent::DraftTranslated("Ngày mai".into()));
        st.on_session_stopped();
        assert_eq!(st.partial_translation, None);
    }

    #[test]
    fn a_new_session_does_not_rewrite_the_previous_sessions_rows() {
        let mut st = state();
        let first = pipeline::next_utterance_id();
        st.apply_pipeline_event(utterance(first, "旧"));
        st.apply_pipeline_event(translated(first, "cũ"));
        st.on_session_stopped();

        // The next session draws its ids from the same process-wide source.
        let second = pipeline::next_utterance_id();
        assert_ne!(first, second);
        st.apply_pipeline_event(utterance(second, "新"));
        st.apply_pipeline_event(translated(second, "mới"));

        let row = |id| st.history.iter().find(|b| b.id == id).unwrap();
        assert_eq!(row(first).translation_text.as_deref(), Some("cũ"));
        assert_eq!(row(second).translation_text.as_deref(), Some("mới"));
    }

    #[test]
    fn pending_line_names_the_loading_model_of_the_sentence_language() {
        assert_eq!(pending_translation_text(SourceLang::Zh, None), "Đang dịch…");
        assert_eq!(
            pending_translation_text(SourceLang::Zh, Some(SourceLang::Zh)),
            "Đang nạp model tiếng Trung…"
        );
        assert_eq!(
            pending_translation_text(SourceLang::En, Some(SourceLang::En)),
            "Đang nạp model tiếng Anh…"
        );
        assert_eq!(pending_translation_text(SourceLang::En, Some(SourceLang::Zh)), "Đang dịch…");
        // Japanese goes through English, so it waits for both engines.
        for loading in [SourceLang::Ja, SourceLang::En] {
            assert_eq!(
                pending_translation_text(SourceLang::Ja, Some(loading)),
                "Đang nạp model tiếng Nhật…"
            );
        }
        assert_eq!(pending_translation_text(SourceLang::En, Some(SourceLang::Ja)), "Đang dịch…");
    }

    #[test]
    fn a_japanese_sentence_has_a_ja_badge() {
        let mut st = state();
        let PipelineEvent::Utterance(mut sentence) = utterance(1, "source") else { unreachable!() };
        sentence.source_lang = SourceLang::Ja;
        st.apply_pipeline_event(PipelineEvent::Utterance(sentence));
        let ctx = egui::Context::default();
        ui_theme::install_fonts(&ctx, Vec::new());
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                paint_float_sub(ui, &st, false);
            });
        });
        let painted = |text: &str| {
            out.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text() == text))
        };
        assert!(painted("JA"));
        assert!(!painted("ZH") && !painted("EN"));
    }
}
