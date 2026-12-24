#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(target_os = "windows")]
mod audio_wasapi;
mod config;
#[cfg(target_os = "windows")]
mod hold_drag_hook;
mod model_manager;
#[cfg(target_os = "windows")]
mod monitors;
mod overlay_window;
mod pipeline;
mod sense_voice;
mod shared_store;
mod platform;
mod tray;
mod ui_theme;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use config::AppConfig;
use overlay_window::VoiceTransApp;
use tray::AppTray;

fn main() -> eframe::Result<()> {
    if std::env::args().any(|a| a == "--diag-pipeline") {
        let dir = std::env::args()
            .nth(2)
            .map(std::path::PathBuf::from)
            .unwrap_or_else(model_manager::resolve_models_dir);
        pipeline::diag_inspect_models(&dir);
        return Ok(());
    }
    if std::env::args().any(|a| a == "--diag-audio") {
        #[cfg(target_os = "windows")]
        run_audio_diag();
        return Ok(());
    }
    if std::env::args().any(|a| a == "--diag-download") {
        let dir = model_manager::resolve_models_dir();
        let st = Arc::new(std::sync::Mutex::new(model_manager::EngineState::Checking));
        model_manager::spawn_download_missing(dir.clone(), st.clone(), || {});
        for _ in 0..20 {
            std::thread::sleep(std::time::Duration::from_millis(500));
            if let Ok(g) = st.lock() {
                eprintln!("[diag-download] dir={} state={g:?}", dir.display());
                if matches!(*g, model_manager::EngineState::Ready | model_manager::EngineState::Error(_)) {
                    break;
                }
            }
        }
        return Ok(());
    }

    let Some(_instance_guard) = platform::acquire_single_instance(|| {
        overlay_window::request_show_main();
    }) else {
        return Ok(());
    };

    platform::enable_dpi_awareness();

    let config = AppConfig::load();
    let is_capturing = Arc::new(AtomicBool::new(false));

    let mut viewport = main_viewport();

    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!(
        "../../../../app/src/main/res/mipmap-xhdpi/ic_launcher.png"
    )) {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    let res = eframe::run_native(
        "VoiceTrans VI",
        native_options,
        Box::new(move |cc| {
            platform::configure_fonts(&cc.egui_ctx);
            ui_theme::apply_theme(&cc.egui_ctx);
            // Dark native title bar too, whatever the system theme.
            cc.egui_ctx.send_viewport_cmd(egui::ViewportCommand::SetTheme(egui::SystemTheme::Dark));
            overlay_window::register_egui_context(cc.egui_ctx.clone());
            let ctx_ticker = cc.egui_ctx.clone();
            let cap_ticker = is_capturing.clone();
            std::thread::spawn(move || {
                // Wakes the UI only when there is something to do: audio to drain while capturing, or the float
                // sub's move highlight turning on or off. Everything else requests its own repaint.
                let mut was_dragging = false;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    if cap_ticker.load(std::sync::atomic::Ordering::Relaxed) {
                        ctx_ticker.request_repaint();
                    }
                    let dragging = platform::is_hold_dragging();
                    if dragging != was_dragging {
                        was_dragging = dragging;
                        ctx_ticker.request_repaint_of(overlay_window::float_viewport_id());
                    }
                }
            });
            let ctx_wake = cc.egui_ctx.clone();
            let tray = AppTray::new(move |action| {
                match action {
                    tray::TrayAction::ShowMain => overlay_window::request_show_main(),
                    tray::TrayAction::OpenSettings => overlay_window::wake_main_window(),
                    tray::TrayAction::Quit => {
                        platform::stop_hooks();
                        std::process::exit(0);
                    }
                    _ => ctx_wake.request_repaint(),
                }
            });
            Ok(Box::new(VoiceTransApp::new(config, is_capturing, tray)))
        }),
    );

    platform::stop_hooks();
    res
}

#[cfg(target_os = "windows")]
fn run_audio_diag() {
    use std::sync::atomic::Ordering;
    let running = Arc::new(AtomicBool::new(true));
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<f32>>(128);
    let handle = audio_wasapi::start_wasapi_loopback(running.clone(), tx);

    let start = std::time::Instant::now();
    let mut chunks = 0usize;
    let mut non_zero_chunks = 0usize;
    let mut max_peak = 0.0f32;
    while start.elapsed() < std::time::Duration::from_secs(3) {
        while let Ok(samples) = rx.try_recv() {
            chunks += 1;
            let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            if peak > 1e-5 {
                non_zero_chunks += 1;
            }
            if peak > max_peak {
                max_peak = peak;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    running.store(false, Ordering::SeqCst);
    let _ = handle.join();
    eprintln!("[diag-audio] chunks={chunks} non_zero_chunks={non_zero_chunks} max_peak={max_peak:.6}");
}

/// The main window. Its `transparent` flag also decides whether eframe's GL config has an alpha channel, and
/// every window (the float sub too) is created with that config: it must be `true` on every platform, or the float
/// sub cannot be see-through and its background opacity has no effect ("Cannot create transparent window: the GL
/// config does not support it"). The main window still paints an opaque canvas.
fn main_viewport() -> egui::ViewportBuilder {
    egui::ViewportBuilder::default()
        .with_title(overlay_window::MAIN_TITLE)
        .with_decorations(true)
        .with_transparent(true)
        .with_taskbar(true)
        .with_inner_size([600.0, 640.0])
        .with_min_inner_size([520.0, 480.0])
}

#[cfg(test)]
mod tests {
    #[test]
    fn gl_config_supports_a_see_through_float_sub() {
        assert_eq!(super::main_viewport().transparent, Some(true));
    }
}
