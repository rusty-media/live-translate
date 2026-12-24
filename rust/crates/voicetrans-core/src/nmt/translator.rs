//! Lazy per-language translator (port of `NmtTranslator.kt`).
//!
//! One engine per source language (envit5 for English, HachimiMT for Chinese, OPUS-MT ja-en for Japanese), each
//! created on first use and released after `idle_unload` without use, on [`NmtTranslator::retain_only`] for a
//! language that does not need it, on [`NmtTranslator::trim_memory`] or on [`NmtTranslator::close`]. Nothing loads
//! at creation: the engines together take more memory than a phone keeps alive.
//!
//! # Japanese
//!
//! There is no direct ja-vi model: Japanese is translated to English by its own engine, then to Vietnamese by the
//! English one. The `Ja` slot and [`NmtTranslator::state`]`(Ja)` therefore stand for the ja-en engine only, and
//! `translate`, `preload` and `retain_only` for `Ja` cover both engines ([`engines_for`]).
//!
//! # Locking
//!
//! * `slots[lang]`: one mutex per language, held while that engine loads, translates or unloads, so an
//!   engine is never released mid-translation.
//! * `translate_lock`: global, held only around `TextEngine::translate`, so translations never run in
//!   parallel, while a load of one language can overlap a translation in the other.
//! * `states` and `timer.state`: leaf mutexes, held for a few instructions, never while taking another lock.
//!
//! Lock order: `slots[lang]` → `translate_lock`, and `slots[lang]` → a leaf. Never the reverse, and never two
//! slot locks at once (`close`, `retain_only` and the two Japanese steps take them one after the other). The timer thread holds
//! `timer.state` only while choosing the next deadline and releases it before taking a slot lock.
//! [`NmtTranslator::trim_memory`] only `try_lock`s the slots, so it never blocks. The listener is called with
//! the changed language's slot lock held, but never the translate lock or a leaf lock.

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ort::environment::Environment;

use crate::error::CoreError;
use crate::translate::SourceLang;

use super::engine::{load_engine, TextEngine, TranslateMode};

/// How long an engine stays loaded after its last use, as on Android.
pub const DEFAULT_IDLE_UNLOAD: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LangEngineState {
    Unloaded,
    Loading,
    Ready,
    /// The last load failed with this message; the next translation or preload retries.
    Failed(String),
}

/// Creates the engine for one language. Called on the thread that needs it, with that language's lock held.
pub type EngineLoader =
    Arc<dyn Fn(SourceLang) -> Result<Box<dyn TextEngine>, CoreError> + Send + Sync>;

/// Told about every change of a language's [`LangEngineState`], on the thread that made it and with that
/// language's lock held: it must not call [`NmtTranslator::translate`] or [`NmtTranslator::close`] (or wait
/// for something that does). [`NmtTranslator::state`], `preload`, `retain_only` and `trim_memory` are fine.
pub type StateListener = Arc<dyn Fn(SourceLang, LangEngineState) + Send + Sync>;

const LANG_COUNT: usize = 3;
const LANGS: [SourceLang; LANG_COUNT] = [SourceLang::En, SourceLang::Zh, SourceLang::Ja];

fn idx(lang: SourceLang) -> usize {
    match lang {
        SourceLang::En => 0,
        SourceLang::Zh => 1,
        SourceLang::Ja => 2,
    }
}

/// The engines a sentence in `lang` goes through, in order. Each is named by the language it reads.
fn engines_for(lang: SourceLang) -> &'static [SourceLang] {
    match lang {
        SourceLang::En => &[SourceLang::En],
        SourceLang::Zh => &[SourceLang::Zh],
        SourceLang::Ja => &[SourceLang::Ja, SourceLang::En],
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".to_string())
}

struct Slot {
    engine: Option<Box<dyn TextEngine>>,
    /// Bumped on every arm and unload; an idle deadline only fires if its generation is still current.
    generation: u64,
}

#[derive(Clone, Copy)]
struct Deadline {
    at: Instant,
    generation: u64,
}

struct TimerState {
    deadlines: [Option<Deadline>; LANG_COUNT],
    shutdown: bool,
}

struct Timer {
    state: Mutex<TimerState>,
    wake: Condvar,
}

pub struct NmtTranslator {
    me: Weak<NmtTranslator>,
    loader: EngineLoader,
    idle_unload: Duration,
    listener: Option<StateListener>,
    slots: [Mutex<Slot>; LANG_COUNT],
    translate_lock: Mutex<()>,
    states: Mutex<[LangEngineState; LANG_COUNT]>,
    closed: AtomicBool,
    timer: Arc<Timer>,
    timer_thread: Mutex<Option<JoinHandle<()>>>,
}

impl NmtTranslator {
    /// Creates the translator and its idle-unload thread. No engine is loaded.
    pub fn new(
        loader: EngineLoader,
        idle_unload: Duration,
        listener: Option<StateListener>,
    ) -> Arc<Self> {
        let timer = Arc::new(Timer {
            state: Mutex::new(TimerState {
                deadlines: [None; LANG_COUNT],
                shutdown: false,
            }),
            wake: Condvar::new(),
        });
        let translator = Arc::new_cyclic(|me| NmtTranslator {
            me: me.clone(),
            loader,
            idle_unload,
            listener,
            slots: LANGS.map(|_| {
                Mutex::new(Slot {
                    engine: None,
                    generation: 0,
                })
            }),
            translate_lock: Mutex::new(()),
            states: Mutex::new(LANGS.map(|_| LangEngineState::Unloaded)),
            closed: AtomicBool::new(false),
            timer: timer.clone(),
            timer_thread: Mutex::new(None),
        });
        let weak = Arc::downgrade(&translator);
        // Without the timer thread engines are simply never unloaded for idleness; everything else works.
        let handle = thread::Builder::new()
            .name("nmt-idle-unload".into())
            .spawn(move || run_timer(&timer, &weak))
            .ok();
        *lock(&translator.timer_thread) = handle;
        translator
    }

    /// Translates `text` to Vietnamese, loading the engines `from` needs first. Blocks; translations are sequential.
    pub fn translate(
        &self,
        text: &str,
        from: SourceLang,
        mode: TranslateMode,
    ) -> Result<String, CoreError> {
        let (&first, rest) = engines_for(from).split_first().expect("every language has an engine");
        let mut out = self.run_engine(text, first, mode)?;
        for &next in rest {
            // Nothing to pass on: don't load the next engine for it.
            if out.trim().is_empty() {
                return Ok(String::new());
            }
            out = self.run_engine(&out, next, mode)?;
        }
        Ok(out)
    }

    /// One engine's step of [`NmtTranslator::translate`]. Holds only `from`'s slot lock.
    fn run_engine(
        &self,
        text: &str,
        from: SourceLang,
        mode: TranslateMode,
    ) -> Result<String, CoreError> {
        let mut slot = self.lock_slot(from);
        if self.closed.load(Ordering::SeqCst) {
            return Err(CoreError::Closed);
        }
        self.ensure_loaded(from, &mut slot)?;
        let engine = slot.engine.as_mut().expect("engine loaded above");
        let outcome = {
            let _serial = lock(&self.translate_lock);
            catch_unwind(AssertUnwindSafe(|| engine.translate(text, mode)))
        };
        match outcome {
            Ok(result) => {
                self.arm_idle(from, &mut slot);
                result
            }
            Err(panic) => {
                // The engine's state is unknown after a panic: drop it, the next sentence reloads.
                self.unload_locked(from, &mut slot);
                Err(CoreError::Internal(format!(
                    "translate panicked: {}",
                    panic_message(panic)
                )))
            }
        }
    }

    /// Loads the engines `lang` needs in the background (and re-arms their idle unload). Returns at once.
    pub fn preload(&self, lang: SourceLang) {
        let engines = engines_for(lang);
        if self.closed.load(Ordering::SeqCst)
            || engines.iter().all(|&l| self.state(l) == LangEngineState::Ready)
        {
            return;
        }
        self.spawn(move |me| {
            for &engine in engines {
                let mut slot = me.lock_slot(engine);
                if me.closed.load(Ordering::SeqCst) {
                    return;
                }
                // A failure is already published as Failed; the next sentence retries.
                if me.ensure_loaded(engine, &mut slot).is_err() {
                    return;
                }
                me.arm_idle(engine, &mut slot);
            }
        });
    }

    /// Releases every engine `lang` does not need, in the background. Returns at once.
    pub fn retain_only(&self, lang: SourceLang) {
        let keep = engines_for(lang);
        self.spawn(move |me| {
            for other in LANGS.into_iter().filter(|l| !keep.contains(l)) {
                let mut slot = me.lock_slot(other);
                me.unload_locked(other, &mut slot);
            }
        });
    }

    /// Releases every engine that is not loading or translating right now. Never blocks.
    pub fn trim_memory(&self) {
        for lang in LANGS {
            let mut slot = match self.slots[idx(lang)].try_lock() {
                Ok(slot) => slot,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => continue,
            };
            self.unload_locked(lang, &mut slot);
        }
    }

    pub fn state(&self, lang: SourceLang) -> LangEngineState {
        lock(&self.states)[idx(lang)].clone()
    }

    /// Waits for a running translation, releases every engine and stops the idle thread. Later
    /// `translate` calls return [`CoreError::Closed`]; `preload` does nothing. Idempotent.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        for lang in LANGS {
            let mut slot = self.lock_slot(lang);
            self.unload_locked(lang, &mut slot);
        }
        self.stop_timer();
        let handle = lock(&self.timer_thread).take();
        if let Some(handle) = handle {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    fn lock_slot(&self, lang: SourceLang) -> MutexGuard<'_, Slot> {
        lock(&self.slots[idx(lang)])
    }

    fn spawn(&self, work: impl FnOnce(&NmtTranslator) + Send + 'static) {
        let Some(me) = self.me.upgrade() else { return };
        let _ = thread::Builder::new()
            .name("nmt-translator".into())
            .spawn(move || work(&me));
    }

    /// Caller holds `lang`'s slot lock.
    fn ensure_loaded(&self, lang: SourceLang, slot: &mut Slot) -> Result<(), CoreError> {
        if slot.engine.is_some() {
            return Ok(());
        }
        self.set_state(lang, LangEngineState::Loading);
        let loaded =
            catch_unwind(AssertUnwindSafe(|| (self.loader)(lang))).unwrap_or_else(|panic| {
                Err(CoreError::Internal(format!(
                    "loading {} panicked: {}",
                    lang.code(),
                    panic_message(panic)
                )))
            });
        match loaded {
            Ok(engine) => {
                slot.engine = Some(engine);
                self.set_state(lang, LangEngineState::Ready);
                Ok(())
            }
            Err(e) => {
                self.set_state(lang, LangEngineState::Failed(e.to_string()));
                Err(e)
            }
        }
    }

    /// Caller holds `lang`'s slot lock. (Re)starts `lang`'s idle countdown.
    fn arm_idle(&self, lang: SourceLang, slot: &mut Slot) {
        if self.closed.load(Ordering::SeqCst) {
            return;
        }
        slot.generation += 1;
        let at = Instant::now().checked_add(self.idle_unload);
        let mut timer = lock(&self.timer.state);
        // A duration too large for Instant means "never unload for idleness".
        timer.deadlines[idx(lang)] = at.map(|at| Deadline {
            at,
            generation: slot.generation,
        });
        self.timer.wake.notify_all();
    }

    /// Caller holds `lang`'s slot lock. Cancels the idle countdown and drops the engine, if any.
    fn unload_locked(&self, lang: SourceLang, slot: &mut Slot) {
        slot.generation += 1;
        lock(&self.timer.state).deadlines[idx(lang)] = None;
        if let Some(engine) = slot.engine.take() {
            let _ = catch_unwind(AssertUnwindSafe(move || drop(engine)));
            self.set_state(lang, LangEngineState::Unloaded);
        }
    }

    /// Runs on the timer thread when a deadline passes.
    fn idle_expired(&self, lang: SourceLang, generation: u64) {
        let mut slot = self.lock_slot(lang);
        if slot.generation == generation {
            self.unload_locked(lang, &mut slot);
        }
    }

    /// Caller holds `lang`'s slot lock (so a language's events are never reordered).
    fn set_state(&self, lang: SourceLang, state: LangEngineState) {
        {
            let mut states = lock(&self.states);
            if states[idx(lang)] == state {
                return;
            }
            states[idx(lang)] = state.clone();
        }
        if let Some(listener) = &self.listener {
            let _ = catch_unwind(AssertUnwindSafe(|| listener(lang, state)));
        }
    }

    fn stop_timer(&self) {
        lock(&self.timer.state).shutdown = true;
        self.timer.wake.notify_all();
    }
}

impl Drop for NmtTranslator {
    /// Stops the timer thread without joining: the last reference may be dropped on that very thread.
    fn drop(&mut self) {
        self.stop_timer();
    }
}

/// The idle-unload thread: sleeps until the earliest deadline, then unloads that language if the deadline
/// is still current. Exits once the translator is closed or dropped.
fn run_timer(timer: &Timer, me: &Weak<NmtTranslator>) {
    loop {
        let (lang, generation) = {
            let mut state = lock(&timer.state);
            loop {
                if state.shutdown {
                    return;
                }
                let next = state
                    .deadlines
                    .iter()
                    .enumerate()
                    .filter_map(|(i, d)| d.map(|d| (i, d)))
                    .min_by_key(|(_, d)| d.at);
                let Some((i, deadline)) = next else {
                    state = timer
                        .wake
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                    continue;
                };
                let now = Instant::now();
                if deadline.at <= now {
                    state.deadlines[i] = None;
                    break (LANGS[i], deadline.generation);
                }
                state = timer
                    .wake
                    .wait_timeout(state, deadline.at - now)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        };
        let Some(translator) = me.upgrade() else {
            return;
        };
        translator.idle_expired(lang, generation);
    }
}

/// English → Vietnamese model folder (VietAI envit5-translation, T5, int8), relative to the models folder.
pub const EN_MODEL_DIR: &str = "nmt/envit5";
/// Chinese → Vietnamese model folder (HachimiMT zh-vi, Marian, int8), relative to the models folder.
pub const ZH_MODEL_DIR: &str = "nmt/hachimi-zh-vi";
/// Japanese → English model folder (Helsinki-NLP opus-mt-ja-en, Marian, int8), relative to the models folder. Its
/// output goes through [`EN_MODEL_DIR`].
pub const JA_MODEL_DIR: &str = "nmt/opus-mt-ja-en";

/// The production loader: English → [`EN_MODEL_DIR`], Chinese → [`ZH_MODEL_DIR`], Japanese → [`JA_MODEL_DIR`], all
/// under `models_dir`.
pub fn onnx_loader(env: Arc<Environment>, models_dir: PathBuf) -> EngineLoader {
    Arc::new(move |lang| -> Result<Box<dyn TextEngine>, CoreError> {
        Ok(match lang {
            SourceLang::En => Box::new(load_engine(&env, &models_dir.join(EN_MODEL_DIR))?),
            SourceLang::Zh => Box::new(load_engine(&env, &models_dir.join(ZH_MODEL_DIR))?),
            SourceLang::Ja => Box::new(load_engine(&env, &models_dir.join(JA_MODEL_DIR))?),
        })
    })
}
