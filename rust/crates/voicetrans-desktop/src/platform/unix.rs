#[cfg(target_os = "linux")]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use display_info::DisplayInfo;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
#[cfg(target_os = "linux")]
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc;
#[cfg(target_os = "linux")]
use voicetrans_core::audio::Resampler;
use voicetrans_core::overlay::{MonitorInfo, MonitorRect};

pub struct SingleInstanceGuard {
    lock_path: PathBuf,
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

pub fn acquire_single_instance(_on_activate: impl Fn() + Send + 'static) -> Option<SingleInstanceGuard> {
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR")
        .or_else(|_| std::env::var("TMPDIR"))
        .unwrap_or_else(|_| "/tmp".to_string());
    let lock_path = PathBuf::from(runtime_dir).join("voicetrans.lock");

    if let Ok(existing) = fs::read_to_string(&lock_path) {
        if let Ok(pid) = existing.trim().parse::<u32>() {
            if is_pid_alive(pid) {
                return None;
            }
        }
        let _ = fs::remove_file(&lock_path);
    }

    if let Ok(mut f) = OpenOptions::new().write(true).create_new(true).open(&lock_path) {
        let _ = writeln!(f, "{}", std::process::id());
        Some(SingleInstanceGuard { lock_path })
    } else {
        None
    }
}

fn is_pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
}

pub fn enable_dpi_awareness() {}

pub fn enumerate_monitors() -> Vec<MonitorInfo> {
    let Ok(displays) = DisplayInfo::all() else {
        return vec![MonitorInfo {
            id: "default".into(),
            name: "Màn hình 1 (Chính)".into(),
            work_area: MonitorRect {
                left: 0,
                top: 0,
                right: 1920,
                bottom: 1040,
            },
            dpi: 96,
            is_primary: true,
        }];
    };

    displays
        .into_iter()
        .enumerate()
        .map(|(i, d)| {
            let idx = i + 1;
            let name = if d.is_primary {
                format!("Màn hình {idx} (Chính)")
            } else {
                format!("Màn hình {idx}")
            };
            MonitorInfo {
                id: d.id.to_string(),
                name,
                work_area: MonitorRect {
                    left: d.x,
                    top: d.y,
                    right: d.x + d.width as i32,
                    bottom: d.y + d.height as i32,
                },
                dpi: (d.scale_factor * 96.0).round() as u32,
                is_primary: d.is_primary,
            }
        })
        .collect()
}

/// Inter is bundled; the system adds Chinese (the first font found is enough).
pub fn configure_fonts(ctx: &egui::Context) {
    // Path, and how far down (in font sizes) its glyphs go to sit level with Inter.
    #[cfg(target_os = "macos")]
    let candidates = [
        // First: its default face is Simplified Chinese (PingFang's is not), in a third of the memory.
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0.22),
        ("/System/Library/Fonts/PingFang.ttc", 0.0),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 0.0),
    ];
    #[cfg(target_os = "linux")]
    let candidates = [
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0.0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0.0),
    ];
    let cjk = candidates.iter().find_map(|&(path, y_offset_factor)| {
        let tweak = egui::FontTweak { y_offset_factor, ..Default::default() };
        Some(("cjk".to_owned(), egui::FontData::from_owned(fs::read(path).ok()?).tweak(tweak)))
    });
    crate::ui_theme::install_fonts(ctx, cjk.into_iter().collect());
}

/// macOS: the sound playing on the machine (browser, Teams, players) through a Core Audio process tap. Never the
/// microphone.
#[cfg(target_os = "macos")]
pub fn start_audio_capture(
    running: Arc<AtomicBool>,
    tx: mpsc::Sender<Vec<f32>>,
) -> std::thread::JoinHandle<()> {
    super::macos_audio::start_system_audio_capture(running, tx)
}

/// Why capture could not start, once, for the UI.
#[cfg(target_os = "macos")]
pub fn take_capture_error() -> Option<String> {
    super::macos_audio::take_capture_error()
}

#[cfg(target_os = "linux")]
pub fn take_capture_error() -> Option<String> {
    None
}

/// Linux: the PipeWire/PulseAudio ".monitor" source (what is playing), else the default input.
#[cfg(target_os = "linux")]
pub fn start_audio_capture(
    running: Arc<AtomicBool>,
    tx: mpsc::Sender<Vec<f32>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let host = cpal::default_host();
        // On Linux (PipeWire/PulseAudio) prefer a ".monitor" source for playback loopback;
        // fallback to default input device.
        let device = host
            .input_devices()
            .ok()
            .and_then(|mut devs| {
                devs.find(|d| {
                    d.name()
                        .map(|n| n.to_lowercase().contains("monitor"))
                        .unwrap_or(false)
                })
            })
            .or_else(|| host.default_input_device());

        let Some(device) = device else {
            return;
        };
        let Ok(config) = device.default_input_config() else {
            return;
        };
        let channels = (config.channels() as usize).max(1);
        let sample_rate = config.sample_rate().0 as f64;
        let running_cb = running.clone();

        let stream = device.build_input_stream(
            &config.into(),
            move |data: &[f32], _| {
                if !running_cb.load(Ordering::Relaxed) {
                    return;
                }
                let mono = Resampler::downmix_to_mono(data, channels);
                let resampled = Resampler::resample_mono(&mono, sample_rate, 16_000.0);
                if !resampled.is_empty() {
                    let _ = tx.try_send(resampled);
                }
            },
            |_err| {},
            None,
        );

        if let Ok(stream) = stream {
            let _ = stream.play();
            while running.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
    })
}

/// Called from the float sub's own viewport. Returns whether its window was there to set up; if not, call again.
pub fn init_float_overlay_window(ctx: &egui::Context, title: &str, locked: bool) -> bool {
    set_float_locked(ctx, locked);
    keep_float_on_top(title)
}

/// Call right before the float sub's window is created (on the UI thread), then [`end_float_creation`].
pub fn begin_float_creation() {
    #[cfg(target_os = "macos")]
    super::macos_hold::begin_float_creation();
}

/// Call once the window exists.
pub fn end_float_creation(_title: &str) {
    #[cfg(target_os = "macos")]
    {
        super::macos_hold::float_everywhere(_title);
        super::macos_hold::end_float_creation();
    }
}

/// Re-applies "above everything, everywhere" to the float sub; cheap when nothing changed it. Returns whether its
/// window exists.
pub fn keep_float_on_top(_title: &str) -> bool {
    #[cfg(target_os = "macos")]
    return super::macos_hold::float_everywhere(_title);
    #[cfg(not(target_os = "macos"))]
    true
}

/// Locked, the float sub lets clicks through. Addressed to the float sub: this is called from the main window too.
pub fn set_float_locked(ctx: &egui::Context, locked: bool) {
    let float_sub = crate::overlay_window::float_viewport_id();
    ctx.send_viewport_cmd_to(float_sub, egui::ViewportCommand::MousePassthrough(locked));
    #[cfg(target_os = "macos")]
    {
        let ctx = ctx.clone();
        super::macos_hold::set_locked(locked, move |x, y| {
            let corner = egui::pos2(x as f32, y as f32);
            ctx.send_viewport_cmd_to(float_sub, egui::ViewportCommand::OuterPosition(corner));
        });
    }
}

/// Where the float sub is on screen, for the locked press-and-hold.
pub fn set_float_rect(_rect: egui::Rect) {
    #[cfg(target_os = "macos")]
    super::macos_hold::set_window_rect((
        _rect.left().round() as i32,
        _rect.top().round() as i32,
        _rect.right().round() as i32,
        _rect.bottom().round() as i32,
    ));
}

pub fn is_hold_dragging() -> bool {
    #[cfg(target_os = "macos")]
    return super::macos_hold::is_dragging();
    #[cfg(not(target_os = "macos"))]
    false
}

pub fn stop_hooks() {}

pub fn init_main_window(_title: &str) {}

pub fn show_main_window_native() {}

pub fn hide_main_window_native() {}
