//! `NmtTranslator` behaviour, ported from `NmtTranslatorTest.kt` with fake engines.
//!
//! Real time, short durations: `IDLE` (50 ms) where idle unloading is under test, `LONG` elsewhere so an idle
//! unload can never race the assertions. Ordering uses channels and barriers; the only sleeps are inside fake
//! engines (to widen an overlap window) and the gap between two uses in the idle test.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use voicetrans_core::error::CoreError;
use voicetrans_core::nmt::translator::{
    EngineLoader, LangEngineState, NmtTranslator, StateListener,
};
use voicetrans_core::nmt::{TextEngine, TranslateMode};
use voicetrans_core::translate::SourceLang;
use voicetrans_core::translate::SourceLang::{En, Ja, Zh};

const IDLE: Duration = Duration::from_millis(50);
const LONG: Duration = Duration::from_secs(600);
const WAIT: Duration = Duration::from_secs(5);

type Hook = Arc<dyn Fn(SourceLang, &str) + Send + Sync>;

fn i(lang: SourceLang) -> usize {
    match lang {
        En => 0,
        Zh => 1,
        Ja => 2,
    }
}

/// Fake engine factory: counts loads, drops (= releases) and translations per language.
#[derive(Default)]
struct Engines {
    loads: [AtomicUsize; 3],
    drops: [AtomicUsize; 3],
    translations: AtomicUsize,
    last_mode: Mutex<Option<TranslateMode>>,
    fail_first: [bool; 3],
    failed: [AtomicBool; 3],
    load_delay: Duration,
    /// Runs at the start of every `translate`.
    hook: Option<Hook>,
}

impl Engines {
    fn new() -> Arc<Self> {
        Arc::new(Engines::default())
    }

    fn with_hook(hook: Hook) -> Arc<Self> {
        Arc::new(Engines {
            hook: Some(hook),
            ..Engines::default()
        })
    }

    fn loads(&self, lang: SourceLang) -> usize {
        self.loads[i(lang)].load(Ordering::SeqCst)
    }

    fn drops(&self, lang: SourceLang) -> usize {
        self.drops[i(lang)].load(Ordering::SeqCst)
    }

    fn loader(self: &Arc<Self>) -> EngineLoader {
        let engines = self.clone();
        Arc::new(move |lang| {
            engines.loads[i(lang)].fetch_add(1, Ordering::SeqCst);
            if !engines.load_delay.is_zero() {
                thread::sleep(engines.load_delay);
            }
            if engines.fail_first[i(lang)] && !engines.failed[i(lang)].swap(true, Ordering::SeqCst)
            {
                return Err(CoreError::ModelFiles(format!(
                    "missing {} model",
                    lang.code()
                )));
            }
            Ok(Box::new(FakeEngine {
                lang,
                engines: engines.clone(),
            }) as Box<dyn TextEngine>)
        })
    }
}

struct FakeEngine {
    lang: SourceLang,
    engines: Arc<Engines>,
}

impl TextEngine for FakeEngine {
    fn translate(&mut self, text: &str, mode: TranslateMode) -> Result<String, CoreError> {
        if let Some(hook) = &self.engines.hook {
            hook(self.lang, text);
        }
        *self.engines.last_mode.lock().unwrap() = Some(mode);
        self.engines.translations.fetch_add(1, Ordering::SeqCst);
        Ok(format!("{}:{}", self.lang.code(), text))
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.engines.drops[i(self.lang)].fetch_add(1, Ordering::SeqCst);
    }
}

type Events = Receiver<(SourceLang, LangEngineState)>;

fn channel_listener() -> (StateListener, Events) {
    let (tx, rx) = mpsc::channel();
    let tx = Mutex::new(tx);
    let listener: StateListener = Arc::new(move |lang, state| {
        let _ = tx.lock().unwrap().send((lang, state));
    });
    (listener, rx)
}

/// Blocks until the listener reports `want` for `lang`.
fn await_state(rx: &Events, lang: SourceLang, want: LangEngineState) {
    loop {
        let (l, s) = rx
            .recv_timeout(WAIT)
            .unwrap_or_else(|_| panic!("no {want:?} for {lang:?} within {WAIT:?}"));
        if l == lang && s == want {
            return;
        }
    }
}

/// A gate a fake engine blocks on: `entered` fires when a translation starts, `release` lets it finish.
struct Gate {
    entered: Mutex<Receiver<SourceLang>>,
    release: mpsc::Sender<()>,
}

fn gated_engines(gated: &'static [SourceLang]) -> (Arc<Engines>, Gate) {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let entered_tx = Mutex::new(entered_tx);
    let release_rx = Mutex::new(release_rx);
    let hook: Hook = Arc::new(move |lang, _| {
        if gated.contains(&lang) {
            entered_tx.lock().unwrap().send(lang).unwrap();
            release_rx
                .lock()
                .unwrap()
                .recv_timeout(WAIT)
                .expect("gate never released");
        }
    });
    (
        Engines::with_hook(hook),
        Gate {
            entered: Mutex::new(entered_rx),
            release: release_tx,
        },
    )
}

impl Gate {
    fn await_entered(&self) -> SourceLang {
        self.entered
            .lock()
            .unwrap()
            .recv_timeout(WAIT)
            .expect("translation never started")
    }

    fn open(&self) {
        self.release.send(()).unwrap();
    }
}

#[test]
fn loads_only_the_language_that_is_translated() {
    let engines = Engines::new();
    let t = NmtTranslator::new(engines.loader(), LONG, None);

    assert_eq!(
        t.translate("hello", En, TranslateMode::Final).unwrap(),
        "EN:hello"
    );

    assert_eq!(engines.loads(En), 1);
    assert_eq!(engines.loads(Zh), 0);
    assert_eq!(t.state(En), LangEngineState::Ready);
    assert_eq!(t.state(Zh), LangEngineState::Unloaded);

    assert_eq!(
        t.translate("你好", Zh, TranslateMode::Final).unwrap(),
        "ZH:你好"
    );
    assert_eq!(engines.loads(Zh), 1);
    assert_eq!(engines.loads(En), 1);
}

#[test]
fn no_engine_loads_at_creation() {
    let engines = Engines::new();
    let (listener, rx) = channel_listener();
    let t = NmtTranslator::new(engines.loader(), IDLE, Some(listener));

    assert_eq!(engines.loads(En) + engines.loads(Zh), 0);
    assert_eq!(t.state(En), LangEngineState::Unloaded);
    assert_eq!(t.state(Zh), LangEngineState::Unloaded);
    assert_eq!(rx.try_recv().ok(), None);
}

#[test]
fn mode_passed_through() {
    let engines = Engines::new();
    let t = NmtTranslator::new(engines.loader(), LONG, None);

    t.translate("x", En, TranslateMode::Draft).unwrap();
    assert_eq!(
        *engines.last_mode.lock().unwrap(),
        Some(TranslateMode::Draft)
    );
    t.translate("x", En, TranslateMode::Final).unwrap();
    assert_eq!(
        *engines.last_mode.lock().unwrap(),
        Some(TranslateMode::Final)
    );
}

#[test]
fn concurrent_callers_share_one_load() {
    let engines = Arc::new(Engines {
        load_delay: Duration::from_millis(20),
        ..Engines::default()
    });
    let t = NmtTranslator::new(engines.loader(), LONG, None);
    let start = Arc::new(Barrier::new(3));

    let callers: Vec<_> = ["a", "b"]
        .into_iter()
        .map(|text| {
            let t = t.clone();
            let start = start.clone();
            thread::spawn(move || {
                start.wait();
                t.translate(text, En, TranslateMode::Final)
            })
        })
        .collect();
    start.wait();
    t.preload(En);

    let results: Vec<_> = callers
        .into_iter()
        .map(|h| h.join().unwrap().unwrap())
        .collect();
    assert_eq!(results, ["EN:a", "EN:b"]);
    assert_eq!(engines.loads(En), 1);
    assert_eq!(t.state(En), LangEngineState::Ready);
}

#[test]
fn load_failure_fails_that_sentence_next_retries() {
    let mut engines = Engines::default();
    engines.fail_first[i(En)] = true;
    let engines = Arc::new(engines);
    let t = NmtTranslator::new(engines.loader(), LONG, None);

    let err = t.translate("one", En, TranslateMode::Final).unwrap_err();
    assert!(err.to_string().contains("missing EN model"), "{err}");
    match t.state(En) {
        LangEngineState::Failed(msg) => assert!(msg.contains("missing EN model"), "{msg}"),
        other => panic!("expected Failed, got {other:?}"),
    }

    assert_eq!(
        t.translate("two", En, TranslateMode::Final).unwrap(),
        "EN:two"
    );
    assert_eq!(engines.loads(En), 2);
    assert_eq!(t.state(En), LangEngineState::Ready);
}

#[test]
fn preload_loads_without_translating() {
    let engines = Engines::new();
    let (listener, rx) = channel_listener();
    let t = NmtTranslator::new(engines.loader(), LONG, Some(listener));

    t.preload(Zh);
    await_state(&rx, Zh, LangEngineState::Ready);

    assert_eq!(engines.loads(Zh), 1);
    assert_eq!(engines.loads(En), 0);
    assert_eq!(engines.translations.load(Ordering::SeqCst), 0);
    assert_eq!(t.state(Zh), LangEngineState::Ready);
}

#[test]
fn preload_returns_at_once_while_a_load_is_running() {
    let engines = Arc::new(Engines {
        load_delay: Duration::from_millis(300),
        ..Engines::default()
    });
    let (listener, rx) = channel_listener();
    let t = NmtTranslator::new(engines.loader(), LONG, Some(listener));

    let started = Instant::now();
    t.preload(En);
    assert!(
        started.elapsed() < Duration::from_millis(250),
        "preload blocked"
    );
    await_state(&rx, En, LangEngineState::Ready);
}

#[test]
fn idle_engine_unloaded_after_timeout_and_reloaded_on_next_use() {
    // A second use inside the idle window must push the unload to at least IDLE after that use. A scheduler
    // stall that stretches the gap between the uses past most of IDLE makes an attempt inconclusive: retry.
    for _attempt in 0..5 {
        let engines = Engines::new();
        let (listener, rx) = channel_listener();
        let t = NmtTranslator::new(engines.loader(), IDLE, Some(listener));

        t.translate("a", En, TranslateMode::Final).unwrap();
        let a_done = Instant::now();
        thread::sleep(IDLE / 2);
        let b_start = Instant::now();
        if b_start - a_done >= IDLE * 3 / 4 {
            continue;
        }
        t.translate("b", En, TranslateMode::Final).unwrap();
        assert_eq!(engines.loads(En), 1, "unloaded before the idle timeout");
        assert_eq!(engines.drops(En), 0);

        await_state(&rx, En, LangEngineState::Unloaded);
        assert!(
            b_start.elapsed() >= IDLE,
            "unloaded {:?} after the last use",
            b_start.elapsed()
        );
        assert_eq!(engines.drops(En), 1);
        assert_eq!(t.state(En), LangEngineState::Unloaded);

        assert_eq!(t.translate("c", En, TranslateMode::Final).unwrap(), "EN:c");
        assert_eq!(engines.loads(En), 2);
        return;
    }
    panic!("scheduler stalls made every attempt inconclusive");
}

#[test]
fn retain_only_releases_the_other_language() {
    let engines = Engines::new();
    let (listener, rx) = channel_listener();
    let t = NmtTranslator::new(engines.loader(), LONG, Some(listener));
    t.translate("a", En, TranslateMode::Final).unwrap();
    t.translate("b", Zh, TranslateMode::Final).unwrap();

    t.retain_only(Zh);
    await_state(&rx, En, LangEngineState::Unloaded);

    assert_eq!(engines.drops(En), 1);
    assert_eq!(engines.drops(Zh), 0);
    assert_eq!(t.state(En), LangEngineState::Unloaded);
    assert_eq!(t.state(Zh), LangEngineState::Ready);
}

#[test]
fn trim_memory_keeps_busy_engine() {
    let (engines, gate) = gated_engines(&[En]);
    let t = NmtTranslator::new(engines.loader(), LONG, None);
    t.translate("idle", Zh, TranslateMode::Final).unwrap();

    let busy = {
        let t = t.clone();
        thread::spawn(move || t.translate("busy", En, TranslateMode::Final))
    };
    assert_eq!(gate.await_entered(), En);

    t.trim_memory(); // must not block on the busy language

    assert_eq!(engines.drops(Zh), 1);
    assert_eq!(t.state(Zh), LangEngineState::Unloaded);
    assert_eq!(engines.drops(En), 0);
    gate.open();
    assert_eq!(busy.join().unwrap().unwrap(), "EN:busy");
    assert_eq!(t.state(En), LangEngineState::Ready);
}

#[test]
fn close_during_translate_waits_then_releases() {
    let (engines, gate) = gated_engines(&[En]);
    let t = NmtTranslator::new(engines.loader(), LONG, None);

    let in_flight = {
        let t = t.clone();
        thread::spawn(move || t.translate("in-flight", En, TranslateMode::Final))
    };
    assert_eq!(gate.await_entered(), En);

    let (closed_tx, closed_rx) = mpsc::channel();
    let closer = {
        let t = t.clone();
        thread::spawn(move || {
            t.close();
            closed_tx.send(()).unwrap();
        })
    };
    // close cannot finish while the translation holds the engine.
    assert_eq!(
        closed_rx.recv_timeout(Duration::from_millis(50)),
        Err(RecvTimeoutError::Timeout)
    );
    assert_eq!(engines.drops(En), 0);

    gate.open();
    assert_eq!(in_flight.join().unwrap().unwrap(), "EN:in-flight");
    closed_rx.recv_timeout(WAIT).expect("close never returned");
    closer.join().unwrap();

    assert_eq!(engines.drops(En), 1);
    assert_eq!(t.state(En), LangEngineState::Unloaded);
    assert!(matches!(
        t.translate("after", En, TranslateMode::Final),
        Err(CoreError::Closed)
    ));
    t.preload(Zh);
    t.close(); // idempotent
    assert_eq!(engines.loads(Zh), 0);
}

#[test]
fn calls_are_serialized_across_languages() {
    let in_flight = Arc::new(AtomicUsize::new(0));
    let overlap = Arc::new(AtomicBool::new(false));
    let hook: Hook = {
        let in_flight = in_flight.clone();
        let overlap = overlap.clone();
        Arc::new(move |_, _| {
            if in_flight.fetch_add(1, Ordering::SeqCst) > 0 {
                overlap.store(true, Ordering::SeqCst);
            }
            thread::sleep(Duration::from_millis(50));
            in_flight.fetch_sub(1, Ordering::SeqCst);
        })
    };
    let engines = Engines::with_hook(hook);
    let t = NmtTranslator::new(engines.loader(), LONG, None);
    let start = Arc::new(Barrier::new(3));

    let jobs: Vec<_> = [("1", En), ("2", Zh), ("3", En)]
        .into_iter()
        .map(|(text, lang)| {
            let t = t.clone();
            let start = start.clone();
            thread::spawn(move || {
                start.wait();
                t.translate(text, lang, TranslateMode::Final)
            })
        })
        .collect();
    for job in jobs {
        job.join().unwrap().unwrap();
    }
    assert!(!overlap.load(Ordering::SeqCst), "calls should not overlap");
}

#[test]
fn listener_sees_loading_then_ready() {
    let engines = Engines::new();
    let (listener, rx) = channel_listener();
    let t = NmtTranslator::new(engines.loader(), LONG, Some(listener));

    t.translate("hello", En, TranslateMode::Final).unwrap();
    t.translate("again", En, TranslateMode::Final).unwrap(); // no state change, no event

    let events: Vec<_> = rx.try_iter().collect();
    assert_eq!(
        events,
        [(En, LangEngineState::Loading), (En, LangEngineState::Ready)]
    );
}

#[test]
fn dropping_the_translator_frees_it_and_its_engines() {
    // The idle thread holds only a weak reference: dropping the last handle drops the translator (which tells
    // the thread to exit) and with it the loader and the loaded engines.
    let engines = Engines::new();
    let t = NmtTranslator::new(engines.loader(), LONG, None);
    t.translate("a", En, TranslateMode::Final).unwrap(); // arms an idle deadline
    assert!(Arc::strong_count(&engines) > 1);

    drop(t);

    assert_eq!(engines.drops(En), 1);
    assert_eq!(Arc::strong_count(&engines), 1);
}

#[test]
fn japanese_goes_through_english() {
    let engines = Engines::new();
    let t = NmtTranslator::new(engines.loader(), LONG, None);

    assert_eq!(
        t.translate("こんにちは", Ja, TranslateMode::Draft).unwrap(),
        "EN:JA:こんにちは"
    );

    assert_eq!(
        *engines.last_mode.lock().unwrap(),
        Some(TranslateMode::Draft)
    );
    assert_eq!(engines.translations.load(Ordering::SeqCst), 2);
    assert_eq!((engines.loads(Ja), engines.loads(En), engines.loads(Zh)), (1, 1, 0));
    assert_eq!(t.state(Ja), LangEngineState::Ready);
    assert_eq!(t.state(En), LangEngineState::Ready);
}

#[test]
fn blank_english_from_japanese_skips_the_english_engine() {
    struct Blank;
    impl TextEngine for Blank {
        fn translate(&mut self, _: &str, _: TranslateMode) -> Result<String, CoreError> {
            Ok(" ".into())
        }
    }
    let loader: EngineLoader = Arc::new(|lang| {
        assert_eq!(lang, Ja);
        Ok(Box::new(Blank) as Box<dyn TextEngine>)
    });
    let t = NmtTranslator::new(loader, LONG, None);

    assert_eq!(t.translate("。", Ja, TranslateMode::Final).unwrap(), "");
    assert_eq!(t.state(En), LangEngineState::Unloaded);
}

#[test]
fn preload_japanese_loads_both_steps() {
    let engines = Engines::new();
    let (listener, rx) = channel_listener();
    let t = NmtTranslator::new(engines.loader(), LONG, Some(listener));

    t.preload(Ja);
    await_state(&rx, Ja, LangEngineState::Ready);
    await_state(&rx, En, LangEngineState::Ready);
    assert_eq!(engines.loads(Zh), 0);

    // Chinese needs neither step: both go, and the next Japanese sentence reloads both.
    t.retain_only(Zh);
    await_state(&rx, Ja, LangEngineState::Unloaded);
    t.translate("a", Ja, TranslateMode::Final).unwrap();
    assert_eq!((engines.loads(Ja), engines.loads(En)), (2, 2));
}

#[test]
fn retain_only_japanese_keeps_english() {
    let engines = Engines::new();
    let (listener, rx) = channel_listener();
    let t = NmtTranslator::new(engines.loader(), LONG, Some(listener));
    t.translate("a", Ja, TranslateMode::Final).unwrap();
    t.translate("b", Zh, TranslateMode::Final).unwrap();

    t.retain_only(Ja);
    await_state(&rx, Zh, LangEngineState::Unloaded);
    assert_eq!((engines.drops(Ja), engines.drops(En)), (0, 0));

    t.retain_only(En);
    await_state(&rx, Ja, LangEngineState::Unloaded);
    assert_eq!(engines.drops(En), 0);
    assert_eq!(t.state(En), LangEngineState::Ready);
}

#[test]
fn missing_japanese_model_fails_the_sentence_without_loading_english() {
    let mut engines = Engines::default();
    engines.fail_first[i(Ja)] = true;
    let engines = Arc::new(engines);
    let t = NmtTranslator::new(engines.loader(), LONG, None);

    let err = t.translate("一", Ja, TranslateMode::Final).unwrap_err();
    assert!(err.to_string().contains("missing JA model"), "{err}");
    assert_eq!(engines.loads(En), 0);
}
