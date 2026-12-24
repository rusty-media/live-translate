//! Press-and-hold move of the **locked** float sub on macOS. Locked, the window ignores the mouse (clicks go to
//! the app below) and so gets no pointer events; this polls the button and the pointer instead, on the same state
//! machine as the Windows mouse hook. The thread is parked while the float sub is unlocked or hidden.

use std::ffi::{c_char, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use voicetrans_core::overlay::{HoldDragAction, HoldDragState, HoldDragStateMachine};

extern "C" {
    fn vt_window_float_everywhere(title: *const c_char) -> i32;
    fn vt_float_creation_begin();
    fn vt_float_creation_end();
    fn vt_mouse_state(x: *mut f64, y: *mut f64) -> i32;
}

static LOCKED: AtomicBool = AtomicBool::new(false);
static DRAGGING: AtomicBool = AtomicBool::new(false);
static WINDOW: Mutex<Option<WindowRect>> = Mutex::new(None);
static POLLER: OnceLock<std::thread::Thread> = OnceLock::new();

/// The float sub on screen: left, top, right, bottom, in points.
pub type WindowRect = (i32, i32, i32, i32);

/// Keeps the float sub over everything, full-screen apps included, on every Space and monitor. Returns whether its
/// window exists yet; repeating it is cheap. Main thread only.
pub fn float_everywhere(title: &str) -> bool {
    let Ok(title) = CString::new(title) else { return false };
    // SAFETY: a valid C string, only read during the call.
    unsafe { vt_window_float_everywhere(title.as_ptr()) != 0 }
}

/// Call before the float sub's window is created, and [`end_float_creation`] once it exists: only then does macOS
/// let it over other apps' full-screen windows. Main thread only.
pub fn begin_float_creation() {
    // SAFETY: no arguments; called on the main thread.
    unsafe { vt_float_creation_begin() }
}

pub fn end_float_creation() {
    // SAFETY: as above.
    unsafe { vt_float_creation_end() }
}

pub fn set_window_rect(rect: WindowRect) {
    if let Ok(mut w) = WINDOW.lock() {
        *w = Some(rect);
    }
}

pub fn is_dragging() -> bool {
    DRAGGING.load(Ordering::Relaxed)
}

/// Starts or stops watching for a press-and-hold; `move_to` places the float sub's top-left corner.
pub fn set_locked(locked: bool, move_to: impl Fn(i32, i32) + Send + 'static) {
    LOCKED.store(locked, Ordering::SeqCst);
    if locked {
        POLLER.get_or_init(|| std::thread::spawn(move || poll(move_to)).thread().clone()).unpark();
    }
}

fn poll(move_to: impl Fn(i32, i32)) {
    let start = Instant::now();
    let mut hold = LockedHold::new();
    loop {
        if !LOCKED.load(Ordering::SeqCst) {
            hold = LockedHold::new();
            DRAGGING.store(false, Ordering::Relaxed);
            std::thread::park();
            continue;
        }
        let (mut x, mut y) = (0.0, 0.0);
        // SAFETY: both pointers are to live locals.
        let down = unsafe { vt_mouse_state(&mut x, &mut y) } != 0;
        let window = WINDOW.lock().ok().and_then(|w| *w);
        let pos = (x.round() as i32, y.round() as i32);
        let action = hold.step(down, pos, window, start.elapsed().as_millis() as u64);
        DRAGGING.store(hold.dragging(), Ordering::Relaxed);
        if let HoldDragAction::MoveTo { x, y } = action {
            move_to(x, y);
        }
        std::thread::sleep(Duration::from_millis(if hold.pressed() { 12 } else { 60 }));
    }
}

struct LockedHold {
    sm: HoldDragStateMachine,
    was_down: bool,
    last_pos: (i32, i32),
}

impl LockedHold {
    fn new() -> Self {
        // `was_down` starts true: a button already held (the click that locked it) is not a press on the float sub.
        Self { sm: HoldDragStateMachine::new(350, 6.0), was_down: true, last_pos: (0, 0) }
    }

    fn pressed(&self) -> bool {
        self.sm.state() != HoldDragState::Idle
    }

    fn dragging(&self) -> bool {
        self.sm.state() == HoldDragState::Dragging
    }

    fn step(&mut self, down: bool, pos: (i32, i32), window: Option<WindowRect>, now_ms: u64) -> HoldDragAction {
        let fresh = down && !self.was_down;
        self.was_down = down;
        let moved = std::mem::replace(&mut self.last_pos, pos) != pos;
        if !down {
            return self.sm.on_up();
        }
        if fresh {
            if let Some((l, t, r, b)) = window {
                if (l..r).contains(&pos.0) && (t..b).contains(&pos.1) {
                    self.sm.on_down(pos.0, pos.1, l, t, now_ms);
                }
            }
            return HoldDragAction::None;
        }
        if self.dragging() && !moved {
            return HoldDragAction::None;
        }
        self.sm.on_move(pos.0, pos.1, now_ms, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: Option<WindowRect> = Some((100, 200, 780, 330));

    fn unpressed() -> LockedHold {
        let mut h = LockedHold::new();
        h.step(false, (0, 0), WINDOW, 0);
        h
    }

    #[test]
    fn locked_float_sub_moves_after_a_350_ms_hold() {
        let mut h = unpressed();
        assert_eq!(h.step(true, (300, 250), WINDOW, 1000), HoldDragAction::None);
        assert_eq!(h.step(true, (301, 250), WINDOW, 1200), HoldDragAction::None);
        assert_eq!(h.step(true, (301, 250), WINDOW, 1350), HoldDragAction::BeginDrag);
        assert!(h.dragging());
        assert_eq!(h.step(true, (350, 280), WINDOW, 1400), HoldDragAction::MoveTo { x: 150, y: 230 });
        assert_eq!(h.step(true, (350, 280), WINDOW, 1412), HoldDragAction::None, "still pointer, no new move");
        assert_eq!(h.step(false, (350, 280), WINDOW, 1500), HoldDragAction::EndDrag);
        assert!(!h.dragging());
    }

    #[test]
    fn clicks_swipes_and_presses_elsewhere_never_move_it() {
        let mut h = unpressed();
        h.step(true, (300, 250), WINDOW, 0);
        assert_eq!(h.step(true, (340, 250), WINDOW, 100), HoldDragAction::None, "swiped before 350 ms");
        assert_eq!(h.step(true, (340, 250), WINDOW, 900), HoldDragAction::None);
        h.step(false, (340, 250), WINDOW, 950);

        h.step(true, (10, 10), WINDOW, 1000); // pressed outside, then dragged over it
        assert_eq!(h.step(true, (300, 250), WINDOW, 2000), HoldDragAction::None);
        assert!(!h.pressed());
    }

    #[test]
    fn a_button_already_down_when_locking_is_ignored() {
        let mut h = LockedHold::new();
        assert_eq!(h.step(true, (300, 250), WINDOW, 0), HoldDragAction::None);
        assert_eq!(h.step(true, (300, 250), WINDOW, 800), HoldDragAction::None);
        assert!(!h.pressed());
    }
}
