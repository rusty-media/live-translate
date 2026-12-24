//! FFI surface behaviour with fake engines (`--features test-hooks`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use voicetrans_core::error::CoreError;
use voicetrans_core::nmt::translator::EngineLoader;
use voicetrans_core::nmt::{TextEngine, TranslateMode};
use voicetrans_core::translate::SourceLang;
use voicetrans_ffi::{
    EngineStateListener, FfiError, FfiLangState, FfiNoiseFilter, FfiSourceLang, FfiTranslateMode,
    FfiTranslator,
};

const LONG: Duration = Duration::from_secs(600);
const WAIT: Duration = Duration::from_secs(5);

struct FakeEngine {
    lang: SourceLang,
    panic_next: Arc<AtomicBool>,
    drops: Arc<AtomicUsize>,
}

impl TextEngine for FakeEngine {
    fn translate(&mut self, text: &str, _mode: TranslateMode) -> Result<String, CoreError> {
        if self.panic_next.swap(false, Ordering::SeqCst) {
            panic!("engine exploded");
        }
        Ok(format!("{}:{text}", self.lang.code()))
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

struct Fakes {
    panic_next: Arc<AtomicBool>,
    drops: Arc<AtomicUsize>,
}

impl Fakes {
    fn new() -> Self {
        Fakes {
            panic_next: Arc::new(AtomicBool::new(false)),
            drops: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn loader(&self) -> EngineLoader {
        let panic_next = self.panic_next.clone();
        let drops = self.drops.clone();
        Arc::new(move |lang| -> Result<Box<dyn TextEngine>, CoreError> {
            Ok(Box::new(FakeEngine {
                lang,
                panic_next: panic_next.clone(),
                drops: drops.clone(),
            }))
        })
    }
}

/// Forwards every state to a channel.
struct ChannelListener(Mutex<Sender<(FfiSourceLang, FfiLangState)>>);

impl EngineStateListener for ChannelListener {
    fn on_state(&self, lang: FfiSourceLang, state: FfiLangState) {
        let _ = self.0.lock().unwrap().send((lang, state));
    }
}

fn channel_listener() -> (
    Box<dyn EngineStateListener>,
    Receiver<(FfiSourceLang, FfiLangState)>,
) {
    let (tx, rx) = mpsc::channel();
    (Box::new(ChannelListener(Mutex::new(tx))), rx)
}

/// Does nothing.
struct NoListener;

impl EngineStateListener for NoListener {
    fn on_state(&self, _lang: FfiSourceLang, _state: FfiLangState) {}
}

fn next(rx: &Receiver<(FfiSourceLang, FfiLangState)>) -> (FfiSourceLang, FfiLangState) {
    rx.recv_timeout(WAIT).expect("listener state")
}

#[test]
fn panic_in_engine_becomes_core_error() {
    let fakes = Fakes::new();
    let translator =
        FfiTranslator::with_loader(fakes.loader(), LONG, Box::new(NoListener)).unwrap();
    fakes.panic_next.store(true, Ordering::SeqCst);

    let err = translator
        .translate("hello".into(), FfiSourceLang::En, FfiTranslateMode::Final)
        .unwrap_err();
    assert!(
        matches!(&err, FfiError::Internal { message } if message.contains("engine exploded")),
        "{err:?}"
    );

    // The panicked engine was dropped; the next sentence reloads and answers.
    let again = translator
        .translate("hello".into(), FfiSourceLang::En, FfiTranslateMode::Draft)
        .unwrap();
    assert_eq!(again, "EN:hello");
    translator.close();
}

#[test]
fn listener_receives_states() {
    let fakes = Fakes::new();
    let (listener, rx) = channel_listener();
    let translator = FfiTranslator::with_loader(fakes.loader(), LONG, listener).unwrap();

    assert_eq!(
        translator
            .translate("hi".into(), FfiSourceLang::En, FfiTranslateMode::Final)
            .unwrap(),
        "EN:hi"
    );
    assert_eq!(next(&rx), (FfiSourceLang::En, FfiLangState::Loading));
    assert_eq!(next(&rx), (FfiSourceLang::En, FfiLangState::Ready));

    // close() releases the engine; the final Unloaded still reaches the listener, then the dispatcher stops.
    translator.close();
    assert_eq!(next(&rx), (FfiSourceLang::En, FfiLangState::Unloaded));
    assert_eq!(fakes.drops.load(Ordering::SeqCst), 1);
    drop(translator);
    // The dispatcher thread dropped the listener (and its sender) when it exited.
    assert_eq!(rx.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
}

/// A listener that blocks in the foreign callback must not block the translator (it is called on a
/// dispatcher thread, not with the language lock held).
#[test]
fn blocked_listener_does_not_block_translation() {
    struct BlockingListener {
        entered: Mutex<Sender<()>>,
        release: Mutex<Receiver<()>>,
    }
    impl EngineStateListener for BlockingListener {
        fn on_state(&self, _lang: FfiSourceLang, _state: FfiLangState) {
            let _ = self.entered.lock().unwrap().send(());
            let _ = self.release.lock().unwrap().recv();
        }
    }

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let fakes = Fakes::new();
    let translator = FfiTranslator::with_loader(
        fakes.loader(),
        LONG,
        Box::new(BlockingListener {
            entered: Mutex::new(entered_tx),
            release: Mutex::new(release_rx),
        }),
    )
    .unwrap();

    let (done_tx, done_rx) = mpsc::channel();
    let t = translator.clone();
    std::thread::spawn(move || {
        let first = t.translate("a".into(), FfiSourceLang::Zh, FfiTranslateMode::Final);
        let second = t.translate("b".into(), FfiSourceLang::Zh, FfiTranslateMode::Final);
        t.trim_memory();
        t.close();
        let _ = done_tx.send((first, second));
    });
    entered_rx.recv_timeout(WAIT).expect("listener called");
    let (first, second) = done_rx
        .recv_timeout(WAIT)
        .expect("translate and close return while the listener is blocked");
    assert_eq!(first.unwrap(), "ZH:a");
    assert_eq!(second.unwrap(), "ZH:b");
    drop(release_tx);
}

#[test]
fn closed_translator_reports_closed() {
    let fakes = Fakes::new();
    let translator =
        FfiTranslator::with_loader(fakes.loader(), LONG, Box::new(NoListener)).unwrap();
    translator.close();
    translator.close();
    let err = translator
        .translate("x".into(), FfiSourceLang::En, FfiTranslateMode::Final)
        .unwrap_err();
    assert!(matches!(err, FfiError::Closed), "{err:?}");
    translator.preload(FfiSourceLang::En);
    translator.retain_only(FfiSourceLang::Zh);
    translator.trim_memory();
}

#[test]
fn drop_without_close_releases_engines() {
    let fakes = Fakes::new();
    let translator =
        FfiTranslator::with_loader(fakes.loader(), LONG, Box::new(NoListener)).unwrap();
    translator
        .translate("x".into(), FfiSourceLang::En, FfiTranslateMode::Final)
        .unwrap();
    translator
        .translate("y".into(), FfiSourceLang::Zh, FfiTranslateMode::Final)
        .unwrap();
    drop(translator);
    assert_eq!(fakes.drops.load(Ordering::SeqCst), 2);
}

#[test]
fn preload_loads_in_background() {
    let fakes = Fakes::new();
    let (listener, rx) = channel_listener();
    let translator = FfiTranslator::with_loader(fakes.loader(), LONG, listener).unwrap();
    translator.preload(FfiSourceLang::Zh);
    assert_eq!(next(&rx), (FfiSourceLang::Zh, FfiLangState::Loading));
    assert_eq!(next(&rx), (FfiSourceLang::Zh, FfiLangState::Ready));
    translator.retain_only(FfiSourceLang::En);
    assert_eq!(next(&rx), (FfiSourceLang::Zh, FfiLangState::Unloaded));
    translator.close();
}

#[test]
fn load_failure_maps_to_model_files_and_failed_state() {
    let (listener, rx) = channel_listener();
    let loader: EngineLoader = Arc::new(|lang| -> Result<Box<dyn TextEngine>, CoreError> {
        Err(CoreError::ModelFiles(format!("missing {}", lang.code())))
    });
    let translator = FfiTranslator::with_loader(loader, LONG, listener).unwrap();
    let err = translator
        .translate("x".into(), FfiSourceLang::En, FfiTranslateMode::Final)
        .unwrap_err();
    assert!(
        matches!(&err, FfiError::ModelFiles { message } if message == "missing EN"),
        "{err:?}"
    );
    assert_eq!(next(&rx), (FfiSourceLang::En, FfiLangState::Loading));
    assert_eq!(
        next(&rx),
        (
            FfiSourceLang::En,
            FfiLangState::Failed {
                message: "model files: missing EN".into()
            }
        )
    );
    translator.close();
}

#[test]
fn constructor_needs_init_runtime() {
    let Err(err) = FfiTranslator::new("/nonexistent".into(), 1000, Box::new(NoListener)) else {
        panic!("created a translator without init_runtime");
    };
    assert!(matches!(err, FfiError::Runtime { .. }), "{err:?}");
}

#[test]
fn init_runtime_with_missing_library_is_runtime_error() {
    let err = voicetrans_ffi::init_runtime("/nonexistent/libonnxruntime.so".into()).unwrap_err();
    assert!(matches!(err, FfiError::Runtime { .. }), "{err:?}");
}

#[test]
fn japanese_uses_both_engines_and_reports_each_state() {
    let fakes = Fakes::new();
    let (listener, rx) = channel_listener();
    let translator = FfiTranslator::with_loader(fakes.loader(), LONG, listener).unwrap();
    translator
        .translate("こんにちは".into(), FfiSourceLang::Ja, FfiTranslateMode::Final)
        .unwrap();
    for lang in [FfiSourceLang::Ja, FfiSourceLang::En] {
        assert_eq!(next(&rx), (lang, FfiLangState::Loading));
        assert_eq!(next(&rx), (lang, FfiLangState::Ready));
    }
    translator.close();
    assert_eq!(fakes.drops.load(Ordering::SeqCst), 2);
}

#[test]
fn noise_filter_splits_the_audio_and_starts_over_after_reset_and_flush() {
    // White noise (xorshift) on a DC offset, in 100 ms chunks like Android's capture.
    let mut state = 0x2545_F491u32;
    let input: Vec<f32> = (0..64_000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            0.2 + 0.05 * (state as f32 / u32::MAX as f32 * 2.0 - 1.0)
        })
        .collect();
    let filter = FfiNoiseFilter::new();
    let run = || {
        let (mut speech, mut for_vad) = (Vec::new(), Vec::new());
        for chunk in input.chunks(1600) {
            let out = filter.process(chunk.to_vec());
            assert_eq!((out.speech.len(), out.for_vad.len()), (chunk.len(), chunk.len()));
            speech.extend(out.speech);
            for_vad.extend(out.for_vad);
        }
        (speech, for_vad)
    };
    let first = run();
    let rms = |x: &[f32]| (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt();
    // From 2 s on: RNNoise needs a moment to settle after the DC step at the start.
    let (speech, for_vad) = (rms(&first.0[32_000..]), rms(&first.1[32_000..]));
    eprintln!("speech {speech}, for_vad {for_vad}");
    // The noise alone has an RMS of 0.05 / sqrt(3) = 0.029: the DC is gone, the noise stays for the recognizer.
    assert!((0.025..0.031).contains(&speech), "speech {speech}");
    assert!(for_vad < 0.35 * speech, "for_vad {for_vad}, speech {speech}");

    filter.reset();
    assert!(run() == first, "state survived the reset");
    let tail = filter.flush();
    assert_eq!((tail.speech.len(), tail.for_vad.len()), (384, 384));
    assert!(run() == first, "flush must reset");
}
