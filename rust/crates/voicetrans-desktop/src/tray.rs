use std::sync::mpsc;
use tray_icon::{
    menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem},
    Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ShowMain,
    OpenSettings,
    ToggleFloatSub,
    ToggleLock,
    ToggleCapture,
    Quit,
}

pub struct AppTray {
    _tray: TrayIcon,
    rx: mpsc::Receiver<TrayAction>,
}

impl AppTray {
    pub fn new(on_wake: impl Fn(TrayAction) + Send + Sync + Clone + 'static) -> Option<Self> {
        let menu = Menu::new();
        let item_main = MenuItem::new("Mở cửa sổ chính", true, None);
        let item_settings = MenuItem::new("Cài đặt…", true, None);
        let item_float = MenuItem::new("Hiện / Ẩn Float Sub", true, None);
        let item_lock = MenuItem::new("Khóa / Mở khóa Float Sub", true, None);
        let item_capture = MenuItem::new("Bắt đầu / Dừng thu âm", true, None);
        let item_quit = MenuItem::new("Thoát VoiceTrans VI", true, None);

        let _ = menu.append(&item_main);
        let _ = menu.append(&item_settings);
        let _ = menu.append(&item_float);
        let _ = menu.append(&item_lock);
        let _ = menu.append(&item_capture);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&item_quit);

        let icon = match build_default_icon() {
            Ok(i) => i,
            Err(e) => {
                eprintln!("[tray] build_default_icon failed: {e}");
                return None;
            }
        };
        let builder = TrayIconBuilder::new()
            .with_tooltip("VoiceTrans VI — Dịch phụ đề trực tiếp")
            .with_icon(icon)
            .with_menu(Box::new(menu));
        // Template: macOS uses only the alpha and draws it white or black to suit the menu bar.
        #[cfg(target_os = "macos")]
        let builder = builder.with_icon_as_template(true);
        let tray = match builder.build() {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[tray] TrayIconBuilder::build failed: {e}");
                return None;
            }
        };

        let (tx, rx) = mpsc::channel::<TrayAction>();

        let tx_tray = tx.clone();
        let wake_tray = on_wake.clone();
        TrayIconEvent::set_event_handler(Some(move |ev: TrayIconEvent| {
            let should_open = matches!(
                ev,
                TrayIconEvent::DoubleClick {
                    button: MouseButton::Left,
                    ..
                } | TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                }
            );
            if should_open {
                let _ = tx_tray.send(TrayAction::ShowMain);
                wake_tray(TrayAction::ShowMain);
            }
        }));

        let id_main: MenuId = item_main.id().clone();
        let id_settings: MenuId = item_settings.id().clone();
        let id_float: MenuId = item_float.id().clone();
        let id_lock: MenuId = item_lock.id().clone();
        let id_capture: MenuId = item_capture.id().clone();
        let id_quit: MenuId = item_quit.id().clone();

        MenuEvent::set_event_handler(Some(move |ev: MenuEvent| {
            let action = if ev.id == id_main {
                Some(TrayAction::ShowMain)
            } else if ev.id == id_settings {
                Some(TrayAction::OpenSettings)
            } else if ev.id == id_float {
                Some(TrayAction::ToggleFloatSub)
            } else if ev.id == id_lock {
                Some(TrayAction::ToggleLock)
            } else if ev.id == id_capture {
                Some(TrayAction::ToggleCapture)
            } else if ev.id == id_quit {
                Some(TrayAction::Quit)
            } else {
                None
            };
            if let Some(act) = action {
                let _ = tx.send(act);
                on_wake(act);
            }
        }));

        Some(Self { _tray: tray, rx })
    }

    pub fn poll_action(&self) -> Option<TrayAction> {
        self.rx.try_recv().ok()
    }
}

/// The macOS menu bar gets the monochrome template glyph, which the system tints to match the bar.
#[cfg(target_os = "macos")]
fn build_default_icon() -> Result<Icon, tray_icon::BadIcon> {
    let (rgba, width, height) = monochrome_template_rgba();
    Icon::from_rgba(rgba, width, height)
}

/// Other platforms don't tint tray icons (black would vanish on a dark taskbar), so they keep the
/// color launcher icon.
#[cfg(not(target_os = "macos"))]
fn build_default_icon() -> Result<Icon, tray_icon::BadIcon> {
    if let Ok(app_ico) = eframe::icon_data::from_png_bytes(include_bytes!(
        "../../../../app/src/main/res/mipmap-mdpi/ic_launcher.png"
    )) {
        return Icon::from_rgba(app_ico.rgba, app_ico.width, app_ico.height);
    }
    let width = 32u32;
    let height = 32u32;
    let rgba = vec![255u8; (width * height * 4) as usize];
    Icon::from_rgba(rgba, width, height)
}

/// Draws the subtitle-bubble glyph as black + alpha RGBA, returned with its width and height.
///
/// 36 px is exactly 2x the 18 pt height `tray-icon` gives menu bar icons, so Retina screens show it
/// unscaled. Straight edges sit on whole pixels; only the curves and the tail are anti-aliased.
#[cfg(any(target_os = "macos", test))]
fn monochrome_template_rgba() -> (Vec<u8>, u32, u32) {
    const SIZE: u32 = 36;
    const SAMPLES: u32 = 8; // per axis, per pixel

    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for py in 0..SIZE {
        for px in 0..SIZE {
            let mut hits = 0;
            for sy in 0..SAMPLES {
                for sx in 0..SAMPLES {
                    let x = px as f32 + (sx as f32 + 0.5) / SAMPLES as f32;
                    let y = py as f32 + (sy as f32 + 0.5) / SAMPLES as f32;
                    hits += u32::from(glyph_contains(x, y));
                }
            }
            let alpha = (hits * 255 / (SAMPLES * SAMPLES)) as u8;
            rgba.extend_from_slice(&[0, 0, 0, alpha]);
        }
    }
    (rgba, SIZE, SIZE)
}

/// Whether a point (in 36x36 icon pixels) is inside the glyph: a rounded bubble with a tail at the
/// bottom left, minus two subtitle lines.
#[cfg(any(target_os = "macos", test))]
fn glyph_contains(x: f32, y: f32) -> bool {
    let bubble = in_rounded_rect(x, y, [2.0, 4.0, 34.0, 27.0], 6.0);
    // Right triangle (9,27) (17,27) (9,34), started inside the bubble so there is no seam.
    let tail = x >= 9.0 && y >= 26.0 && (x - 9.0) / 8.0 + (y - 27.0) / 7.0 <= 1.0;
    let lines = in_rounded_rect(x, y, [8.0, 10.0, 28.0, 13.0], 1.5)
        || in_rounded_rect(x, y, [8.0, 18.0, 22.0, 21.0], 1.5);
    (bubble || tail) && !lines
}

/// `rect` is `[left, top, right, bottom]`.
#[cfg(any(target_os = "macos", test))]
fn in_rounded_rect(x: f32, y: f32, rect: [f32; 4], radius: f32) -> bool {
    let [left, top, right, bottom] = rect;
    let dx = x - x.clamp(left + radius, right - radius);
    let dy = y - y.clamp(top + radius, bottom - radius);
    dx * dx + dy * dy <= radius * radius
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alpha_at(x: u32, y: u32) -> u8 {
        let (rgba, width, _) = monochrome_template_rgba();
        rgba[((y * width + x) * 4 + 3) as usize]
    }

    #[test]
    fn template_icon_has_valid_dimensions() {
        let (rgba, width, height) = monochrome_template_rgba();
        assert_eq!((width, height), (36, 36));
        assert_eq!(rgba.len(), (width * height * 4) as usize);
        assert!(Icon::from_rgba(rgba, width, height).is_ok());
    }

    #[test]
    fn template_icon_is_pure_black() {
        let (rgba, _, _) = monochrome_template_rgba();
        assert!(rgba.chunks_exact(4).all(|p| p[..3] == [0, 0, 0]));
    }

    #[test]
    fn template_icon_has_silhouette_cutouts_and_smooth_edges() {
        let (rgba, _, _) = monochrome_template_rgba();
        assert!(rgba.chunks_exact(4).any(|p| p[3] > 0 && p[3] < 255));

        assert_eq!(alpha_at(0, 0), 0, "background");
        assert_eq!(alpha_at(18, 11), 0, "first subtitle line");
        assert_eq!(alpha_at(15, 19), 0, "second subtitle line");
        assert_eq!(alpha_at(18, 15), 255, "bubble body between the lines");
        assert_eq!(alpha_at(10, 29), 255, "speech tail");
    }
}
