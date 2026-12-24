use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;
use voicetrans_core::overlay::MonitorInfo;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HWND, WAIT_OBJECT_0,
};
use windows::Win32::System::Threading::{
    CreateEventW, CreateMutexW, SetEvent, WaitForSingleObject, INFINITE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, GetWindowLongPtrW, SetForegroundWindow, SetWindowLongPtrW, SetWindowPos,
    ShowWindow, ShowWindowAsync, GWL_EXSTYLE, HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SW_HIDE,
    SW_RESTORE, SW_SHOW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
};

static MAIN_HWND: AtomicIsize = AtomicIsize::new(0);

use crate::audio_wasapi;
use crate::hold_drag_hook;
use crate::monitors;

pub struct SingleInstanceGuard {
    mutex: HANDLE,
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.mutex.is_invalid() {
                let _ = CloseHandle(self.mutex);
            }
        }
    }
}

pub fn acquire_single_instance(on_activate: impl Fn() + Send + 'static) -> Option<SingleInstanceGuard> {
    unsafe {
        let mutex_name: Vec<u16> = "Local\\VoiceTrans_SingleInstance_Mutex\0"
            .encode_utf16()
            .collect();
        let event_name: Vec<u16> = "Local\\VoiceTrans_ShowSettings_Event\0"
            .encode_utf16()
            .collect();

        let mutex = CreateMutexW(None, false, PCWSTR(mutex_name.as_ptr())).ok()?;
        let already_running = GetLastError() == ERROR_ALREADY_EXISTS;

        let event = CreateEventW(None, false, false, PCWSTR(event_name.as_ptr())).ok()?;

        if already_running {
            let _ = SetEvent(event);
            let _ = CloseHandle(event);
            let _ = CloseHandle(mutex);
            return None;
        }

        let event_raw = event.0 as isize;
        std::thread::spawn(move || {
            let ev = HANDLE(event_raw as *mut _);
            loop {
                if WaitForSingleObject(ev, INFINITE) == WAIT_OBJECT_0 {
                    on_activate();
                } else {
                    break;
                }
            }
        });

        Some(SingleInstanceGuard { mutex })
    }
}

pub fn enable_dpi_awareness() {
    monitors::enable_per_monitor_v2_dpi();
}

pub fn enumerate_monitors() -> Vec<MonitorInfo> {
    monitors::enumerate_monitors()
}

/// Inter is bundled; Windows adds Chinese and symbols.
pub fn configure_fonts(ctx: &egui::Context) {
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
    let fonts_dir = std::path::Path::new(&windir).join("Fonts");
    let fallbacks = ["msyh.ttc", "seguisym.ttf"]
        .into_iter()
        .filter_map(|file| {
            let bytes = std::fs::read(fonts_dir.join(file)).ok()?;
            Some((file.to_owned(), egui::FontData::from_owned(bytes)))
        })
        .collect();
    crate::ui_theme::install_fonts(ctx, fallbacks);
}

pub fn start_audio_capture(
    running: Arc<AtomicBool>,
    tx: mpsc::Sender<Vec<f32>>,
) -> std::thread::JoinHandle<()> {
    audio_wasapi::start_wasapi_loopback(running, tx)
}

/// WASAPI loopback reports nothing here.
pub fn take_capture_error() -> Option<String> {
    None
}

/// The float sub's background is painted by egui into a per-pixel transparent window, as on macOS. Never give the
/// window a constant alpha (`SetLayeredWindowAttributes` with `LWA_ALPHA`): that fades the subtitle text too.
///
/// Returns whether the window was there to set up; if not, call again.
pub fn init_float_overlay_window(_ctx: &egui::Context, title: &str, locked: bool) -> bool {
    unsafe {
        let wide: Vec<u16> = format!("{title}\0").encode_utf16().collect();
        if let Ok(hwnd) = FindWindowW(None, PCWSTR(wide.as_ptr())) {
            if !hwnd.is_invalid() {
                let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
                let extra = (WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0 | WS_EX_TOPMOST.0) as isize;
                SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex | extra);
                hold_drag_hook::set_overlay_hwnd(hwnd.0 as isize);
                hold_drag_hook::set_locked_state(locked);
                return keep_float_on_top(title);
            }
        }
    }
    false
}

/// Nothing to prepare on Windows.
pub fn begin_float_creation() {}

pub fn end_float_creation(_title: &str) {}

/// Puts the float sub in the topmost band, above borderless full-screen windows on any monitor. The extended style
/// alone does not: Windows only moves a window there through `SetWindowPos`. Returns whether its window exists.
pub fn keep_float_on_top(title: &str) -> bool {
    unsafe {
        let wide: Vec<u16> = format!("{title}\0").encode_utf16().collect();
        match FindWindowW(None, PCWSTR(wide.as_ptr())) {
            Ok(hwnd) if !hwnd.is_invalid() => {
                let _ = SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
                true
            }
            _ => false,
        }
    }
}

pub fn set_float_locked(_ctx: &egui::Context, locked: bool) {
    hold_drag_hook::set_locked_state(locked);
}

pub fn is_hold_dragging() -> bool {
    hold_drag_hook::is_hold_dragging()
}

pub fn stop_hooks() {
    hold_drag_hook::stop_hold_drag_hook();
}

pub fn init_main_window(title: &str) {
    unsafe {
        let wide: Vec<u16> = format!("{title}\0").encode_utf16().collect();
        if let Ok(hwnd) = FindWindowW(None, PCWSTR(wide.as_ptr())) {
            if !hwnd.is_invalid() {
                MAIN_HWND.store(hwnd.0 as isize, Ordering::SeqCst);
            }
        }
    }
}

pub fn show_main_window_native() {
    let raw = MAIN_HWND.load(Ordering::SeqCst);
    if raw != 0 {
        unsafe {
            let hwnd = HWND(raw as *mut _);
            let _ = ShowWindowAsync(hwnd, SW_SHOW);
            let _ = ShowWindowAsync(hwnd, SW_RESTORE);
            let _ = SetForegroundWindow(hwnd);
        }
    }
}

pub fn hide_main_window_native() {
    let raw = MAIN_HWND.load(Ordering::SeqCst);
    if raw != 0 {
        unsafe {
            let _ = ShowWindow(HWND(raw as *mut _), SW_HIDE);
        }
    }
}
