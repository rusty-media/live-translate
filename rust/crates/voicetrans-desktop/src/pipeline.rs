use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;
use tokio::sync::mpsc;
use voicetrans_core::denoise::{Denoiser, ProcessedAudio};
use voicetrans_core::nmt::engine::TranslateMode;
use voicetrans_core::nmt::translator::{
    onnx_loader, LangEngineState, NmtTranslator, StateListener, DEFAULT_IDLE_UNLOAD,
};
use voicetrans_core::runtime;
use voicetrans_core::segmenter::{SegmentEvent, Segmenter, SegmenterConfig, SAMPLE_RATE};
use voicetrans_core::session::{Utterance, UtteranceKind};
use voicetrans_core::translate::{
    CjkRatioLanguageDetector, LanguageDetector, SourceLang, SourceMode,
};

use crate::model_manager;
use crate::sense_voice::SherpaSenseVoice;

/// SenseVoice threads (the benchmark used 2; Android uses the same).
const ASR_THREADS: i32 = 2;

/// Translations always go into Vietnamese, offline.
pub const TARGET_LANG: &str = "vi";

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    Partial(String),
    /// A finished sentence, emitted at once with `translation: None`; its [`PipelineEvent::Translated`] follows.
    Utterance(Utterance),
    /// The translation of utterance `id`, or why it failed.
    Translated {
        id: i64,
        result: Result<String, String>,
    },
    /// A quick (draft-mode) translation of the sentence still being spoken; replaced by the sentence's
    /// [`PipelineEvent::Translated`] once it ends.
    DraftTranslated(String),
    /// The language whose model is loading now, or `None` once no model is loading.
    LoadingModel(Option<SourceLang>),
    Warning(String),
}

/// A finished sentence waiting for translation: `(utterance id, text, source language)`.
pub type TranslationRequest = (i64, String, SourceLang);

static NEXT_UTTERANCE_ID: AtomicI64 = AtomicI64::new(1);

/// A fresh subtitle id, unique for the whole process: sessions restart (stop/start, source-mode change)
/// while the transcript keeps earlier rows, and a `Translated` event finds its row by id.
pub fn next_utterance_id() -> i64 {
    NEXT_UTTERANCE_ID.fetch_add(1, Ordering::Relaxed)
}

type Wake = Arc<dyn Fn() + Send + Sync>;

/// Makes `on_wake` callable from any thread (the listener runs on whichever thread loads a model).
fn shared_wake(on_wake: impl Fn() + Send + 'static) -> Wake {
    let on_wake = Mutex::new(on_wake);
    Arc::new(move || (on_wake.lock().unwrap_or_else(PoisonError::into_inner))())
}

/// Whether the sentence being spoken has grown enough since the last draft to translate it again (same rule
/// as Android's `DraftPolicy`): English from 3 words, then every 2 more; Chinese and Japanese from 4
/// characters, then every 3 more.
pub fn should_draft(text: &str, last_drafted: Option<&str>, lang: SourceLang) -> bool {
    let text = text.trim();
    if text.is_empty() {
        return false;
    }
    let size = |t: &str| match lang {
        SourceLang::En => t.split_whitespace().count(),
        SourceLang::Zh | SourceLang::Ja => t.chars().filter(|c| !c.is_whitespace()).count(),
    };
    let (first, step) = match lang {
        SourceLang::En => (3, 2),
        SourceLang::Zh | SourceLang::Ja => (4, 3),
    };
    match last_drafted {
        None => size(text) >= first,
        Some(last) => size(text) >= size(last) + step,
    }
}

#[derive(Default)]
struct DraftSlot {
    pending: Option<(String, SourceLang)>,
    /// Bumped when a sentence ends, so a draft of the finished sentence is never shown after it.
    sentence: u64,
}

/// The latest draft request: the ASR thread offers the sentence being spoken, the worker takes only the newest.
#[derive(Clone, Default)]
pub struct Drafts(Arc<Mutex<DraftSlot>>);

impl Drafts {
    fn slot(&self) -> std::sync::MutexGuard<'_, DraftSlot> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Replaces any pending draft with this text.
    pub fn offer(&self, text: String, lang: SourceLang) {
        self.slot().pending = Some((text, lang));
    }

    /// The sentence ended (its Final is queued): drop its pending draft and any draft still being translated.
    pub fn end_sentence(&self) {
        let mut slot = self.slot();
        slot.pending = None;
        slot.sentence += 1;
    }

    fn take(&self) -> Option<(u64, String, SourceLang)> {
        let mut slot = self.slot();
        let sentence = slot.sentence;
        slot.pending.take().map(|(t, l)| (sentence, t, l))
    }

    fn sentence(&self) -> u64 {
        self.slot().sentence
    }
}

/// How long the worker waits for a finished sentence before it translates the newest draft.
const DRAFT_POLL: Duration = Duration::from_millis(40);

/// Translates the queued sentences one after another (FINAL mode) and reports each as
/// [`PipelineEvent::Translated`]; between sentences it translates the newest draft (DRAFT mode) and reports
/// [`PipelineEvent::DraftTranslated`]. Finished sentences always go first. Sending to the queue never blocks,
/// so the ASR thread never waits for a translation. Ends when the queue's sender or the event receiver is
/// dropped, then closes `translator`.
pub fn spawn_translation_worker(
    translator: Arc<NmtTranslator>,
    rx: Receiver<TranslationRequest>,
    drafts: Drafts,
    events: Sender<PipelineEvent>,
    on_wake: impl Fn() + Send + 'static,
) -> JoinHandle<()> {
    std::thread::Builder::new()
        .name("translation-worker".into())
        .spawn(move || {
            loop {
                match rx.recv_timeout(DRAFT_POLL) {
                    Ok((id, text, lang)) => {
                        let result = translator
                            .translate(&text, lang, TranslateMode::Final)
                            .map_err(|e| e.to_string());
                        if events.send(PipelineEvent::Translated { id, result }).is_err() {
                            break;
                        }
                        on_wake();
                        continue;
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
                let Some((sentence, text, lang)) = drafts.take() else { continue };
                // A failed draft is not shown: the sentence's final translation reports any error.
                if let Ok(t) = translator.translate(&text, lang, TranslateMode::Draft) {
                    if drafts.sentence() == sentence {
                        if events.send(PipelineEvent::DraftTranslated(t)).is_err() {
                            break;
                        }
                        on_wake();
                    }
                }
            }
            translator.close();
        })
        .expect("spawn translation worker")
}

fn lang_index(lang: SourceLang) -> usize {
    match lang {
        SourceLang::En => 0,
        SourceLang::Zh => 1,
        SourceLang::Ja => 2,
    }
}

/// Forwards model loading to the UI as [`PipelineEvent::LoadingModel`]. It only records the state, sends an
/// event and wakes the UI: the translator calls it with a language lock held.
fn loading_listener(events: Sender<PipelineEvent>, on_wake: Wake) -> StateListener {
    let loading = Mutex::new([false; 3]);
    Arc::new(move |lang, state| {
        let now = {
            let mut loading = loading.lock().unwrap_or_else(PoisonError::into_inner);
            loading[lang_index(lang)] = state == LangEngineState::Loading;
            [SourceLang::Zh, SourceLang::Ja, SourceLang::En]
                .into_iter()
                .find(|&l| loading[lang_index(l)])
        };
        let _ = events.send(PipelineEvent::LoadingModel(now));
        on_wake();
    })
}

pub fn diag_inspect_models(models_dir: &Path) {
    let ort_path = model_manager::resolve_ort_lib_path(models_dir);
    let sherpa_path = model_manager::resolve_sherpa_c_api_path(models_dir);
    eprintln!("[diag-pipeline] ort_path={} exists={}", ort_path.display(), ort_path.exists());
    eprintln!("[diag-pipeline] sherpa_path={} exists={}", sherpa_path.display(), sherpa_path.exists());

    let env = match runtime::init(&ort_path) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("[diag-pipeline] ort init error: {err}");
            return;
        }
    };

    let vad_path = models_dir.join("vad/silero_vad.onnx");
    eprintln!("[diag-pipeline] loading VAD {} (exists={})", vad_path.display(), vad_path.exists());
    match Session::builder(&env).and_then(|mut b| b.commit_from_file(&vad_path)) {
        Ok(sess) => {
            for inp in sess.inputs() {
                eprintln!("  IN  name={} type={:?}", inp.name(), inp.dtype());
            }
            for out in sess.outputs() {
                eprintln!("  OUT name={} type={:?}", out.name(), out.dtype());
            }
        }
        Err(e) => eprintln!("  LOAD ERR: {e}"),
    }

    match SherpaSenseVoice::load(
        &sherpa_path,
        &models_dir.join(model_manager::ASR_MODEL),
        &models_dir.join(model_manager::ASR_TOKENS),
        "",
        ASR_THREADS,
    ) {
        Ok(asr) => {
            let fake_audio: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.05).collect();
            eprintln!("[diag-pipeline] SenseVoice init & decode test OK: result='{}'", asr.decode(&fake_audio));
        }
        Err(e) => eprintln!("[diag-pipeline] SenseVoice load err: {e}"),
    }
}

/// The optional noise filter in front of the VAD. It can be switched while audio flows: no captured audio is lost.
#[derive(Default)]
struct NoiseFilter {
    /// `Some` while the filter is on.
    denoiser: Option<Denoiser>,
}

impl NoiseFilter {
    /// Appends `chunk` to both versions in `out`: filtered if `on`, else the raw samples in both.
    fn feed(&mut self, chunk: &[f32], on: bool, out: &mut ProcessedAudio) {
        let mut append = |speech: &[f32], for_vad: &[f32]| {
            out.speech.extend_from_slice(speech);
            out.for_vad.extend_from_slice(for_vad);
        };
        if on {
            let audio = self.denoiser.get_or_insert_with(Denoiser::new).process_split(chunk);
            append(&audio.speech, &audio.for_vad);
        } else {
            if let Some(mut denoiser) = self.denoiser.take() {
                let tail = denoiser.flush();
                append(&tail.speech, &tail.for_vad);
            }
            append(chunk, chunk);
        }
    }
}

/// Audio → noise filter → VAD (denoised audio) → segmenter → SenseVoice (offline ASR; both hear the audio that is only
/// high-passed) on this thread; each Final is emitted untranslated and queued for the
/// translation worker (Vietnamese, offline, through the shared core). The source language of a Final is
/// `source_mode`'s fixed language, or detected from the text in `Auto`. The mode is fixed for the pipeline's
/// lifetime: the app restarts the pipeline when the user changes it. `noise_suppression` is read for every chunk, so
/// the filter follows its switch at once; each session starts with a fresh one.
pub fn spawn_asr_translate_pipeline(
    models_dir: std::path::PathBuf,
    source_mode: SourceMode,
    noise_suppression: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    mut audio_rx: mpsc::Receiver<Vec<f32>>,
    event_tx: Sender<PipelineEvent>,
    on_wake: impl Fn() + Send + 'static,
) -> JoinHandle<()> {
    let on_wake = shared_wake(on_wake);
    std::thread::spawn(move || {
        let ort_path = model_manager::resolve_ort_lib_path(&models_dir);
        let env = match runtime::init(&ort_path) {
            Ok(env) => env,
            Err(e) => {
                let _ = event_tx.send(PipelineEvent::Warning(format!(
                    "Không nạp được ONNX Runtime: {e}"
                )));
                on_wake();
                return;
            }
        };

        // Nothing loads here: the fixed language is preloaded below, other languages on first use.
        let translator = NmtTranslator::new(
            onnx_loader(env.clone(), models_dir.clone()),
            DEFAULT_IDLE_UNLOAD,
            Some(loading_listener(event_tx.clone(), on_wake.clone())),
        );
        if let Some(lang) = source_mode.fixed() {
            translator.retain_only(lang);
            translator.preload(lang);
        }
        let (translate_tx, translate_rx) = std::sync::mpsc::channel::<TranslationRequest>();
        let worker_wake = on_wake.clone();
        // Not joined: it finishes the sentence in hand, then ends once `translate_tx` is dropped.
        let drafts = Drafts::default();
        let _worker = spawn_translation_worker(translator, translate_rx, drafts.clone(), event_tx.clone(), move || {
            worker_wake()
        });

        let vad_path = models_dir.join("vad/silero_vad.onnx");
        let mut vad = match SileroVad::load(&env, &vad_path) {
            Ok(v) => Some(v),
            Err(e) => {
                let _ = event_tx.send(PipelineEvent::Warning(format!("Lỗi nạp VAD: {e}")));
                on_wake();
                None
            }
        };

        let sherpa_path = model_manager::resolve_sherpa_c_api_path(&models_dir);
        let asr = match SherpaSenseVoice::load(
            &sherpa_path,
            &models_dir.join(model_manager::ASR_MODEL),
            &models_dir.join(model_manager::ASR_TOKENS),
            source_mode.fixed().map(asr_language).unwrap_or(""),
            ASR_THREADS,
        ) {
            Ok(a) => a,
            Err(e) => {
                let _ = event_tx.send(PipelineEvent::Warning(format!("Lỗi nạp SenseVoice ASR: {e}")));
                on_wake();
                return;
            }
        };

        let lang_det = CjkRatioLanguageDetector;
        let mut pcm_ring = ProcessedAudio::default();
        let mut noise_filter = NoiseFilter::default();
        let mut segmenter = Segmenter::new(SegmenterConfig::default());
        let mut last_partial = String::new();
        let mut last_drafted: Option<String> = None;
        // Offers a draft of the sentence being spoken when it has grown enough (Android's rule).
        let offer_draft = |text: &str, last_drafted: &mut Option<String>| {
            let lang = source_mode.fixed().unwrap_or_else(|| lang_det.detect(text));
            if should_draft(text, last_drafted.as_deref(), lang) {
                drafts.offer(text.to_string(), lang);
                *last_drafted = Some(text.to_string());
            }
        };

        let handle = |event: SegmentEvent,
                          last_partial: &mut String,
                          last_drafted: &mut Option<String>| match event {
            SegmentEvent::Partial(samples) => {
                let text = asr.decode(&samples);
                if !text.is_empty() && text != *last_partial {
                    *last_partial = text.clone();
                    offer_draft(&text, last_drafted);
                    let _ = event_tx.send(PipelineEvent::Partial(text));
                    on_wake();
                }
            }
            SegmentEvent::Final { samples, start, end } => {
                let final_text = asr.decode(&samples);
                last_partial.clear();
                *last_drafted = None;
                drafts.end_sentence();
                if final_text.is_empty() {
                    // Clears the grey partial of a segment that decoded to nothing.
                    let _ = event_tx.send(PipelineEvent::Partial(String::new()));
                    on_wake();
                    return;
                }
                let src_lang = source_mode.fixed().unwrap_or_else(|| lang_det.detect(&final_text));
                let id = next_utterance_id();
                let utt = Utterance {
                    id,
                    kind: UtteranceKind::Speech,
                    source: final_text.clone(),
                    source_lang: src_lang,
                    target_lang: TARGET_LANG.to_string(),
                    translation: None,
                    translation_failed: false,
                    timestamp_ms: start * 1000 / SAMPLE_RATE as u64,
                    end_ms: end * 1000 / SAMPLE_RATE as u64,
                };
                let _ = event_tx.send(PipelineEvent::Utterance(utt));
                // Unbounded queue: never blocks this thread.
                let _ = translate_tx.send((id, final_text, src_lang));
                on_wake();
            }
        };

        while running.load(Ordering::Relaxed) {
            let Some(chunk) = audio_rx.blocking_recv() else { break };
            let denoise = noise_suppression.load(Ordering::Relaxed);
            noise_filter.feed(&chunk, denoise, &mut pcm_ring);
            while let Ok(more) = audio_rx.try_recv() {
                noise_filter.feed(&more, denoise, &mut pcm_ring);
            }

            while pcm_ring.speech.len() >= 512 {
                let frame: Vec<f32> = pcm_ring.speech.drain(..512).collect();
                let vad_frame: Vec<f32> = pcm_ring.for_vad.drain(..512).collect();
                let is_speech = if let Some(v) = vad.as_mut() {
                    v.is_speech(&vad_frame).unwrap_or_else(|_| rms_energy(&vad_frame) > 0.012)
                } else {
                    rms_energy(&vad_frame) > 0.012
                };
                let was_in_speech = segmenter.in_speech();
                let event = segmenter.push(&frame, is_speech);
                if was_in_speech && !segmenter.in_speech() {
                    if let Some(v) = vad.as_mut() {
                        v.reset();
                    }
                }
                if let Some(event) = event {
                    handle(event, &mut last_partial, &mut last_drafted);
                }
            }
        }
        if let Some(event) = segmenter.flush() {
            handle(event, &mut last_partial, &mut last_drafted);
        }
    })
}

/// SenseVoice's language hint for a fixed source mode ("" = auto-detect).
fn asr_language(lang: SourceLang) -> &'static str {
    match lang {
        SourceLang::En => "en",
        SourceLang::Zh => "zh",
        SourceLang::Ja => "ja",
    }
}

fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples.iter().map(|s| s * s).sum();
    (sum / samples.len() as f32).sqrt()
}

struct SileroVad {
    session: Session,
    h: Vec<f32>,
    c: Vec<f32>,
    state_dim: usize,
    is_v5: bool,
    has_x_input: bool,
}

impl SileroVad {
    fn load(env: &Environment, path: &Path) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(|e| e.to_string())?
            .with_intra_threads(1)
            .map_err(|e| e.to_string())?
            .commit_from_file(path)
            .map_err(|e| e.to_string())?;

        let is_v5 = session.inputs().iter().any(|i| i.name() == "state");
        let has_x_input = session.inputs().iter().any(|i| i.name() == "x");
        let state_dim = if is_v5 { 128 } else { 64 };
        let h = vec![0.0f32; 2 * state_dim];
        let c = vec![0.0f32; 2 * state_dim];
        Ok(Self {
            session,
            h,
            c,
            state_dim,
            is_v5,
            has_x_input,
        })
    }

    fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    fn is_speech(&mut self, chunk: &[f32]) -> Result<bool, String> {
        let n = chunk.len();
        if n != 512 {
            return Ok(false);
        }
        let t_audio = Tensor::from_array(([1usize, n], chunk.to_vec())).map_err(|e| e.to_string())?;
        let t_sr = Tensor::from_array(([1usize], vec![16000i64])).map_err(|e| e.to_string())?;

        let prob = if self.is_v5 {
            let t_state = Tensor::from_array(([2usize, 1, self.state_dim], self.h.clone()))
                .map_err(|e| e.to_string())?;
            let outputs = self
                .session
                .run(ort::inputs![
                    "input" => t_audio,
                    "state" => t_state,
                    "sr" => t_sr
                ])
                .map_err(|e| e.to_string())?;
            let (_shape, out_state) = outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let h_len = self.h.len();
            if out_state.len() >= h_len {
                self.h.copy_from_slice(&out_state[..h_len]);
            }
            let (_p_shape, p_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            p_data.first().copied().unwrap_or(0.0)
        } else {
            let t_h = Tensor::from_array(([2usize, 1, self.state_dim], self.h.clone()))
                .map_err(|e| e.to_string())?;
            let t_c = Tensor::from_array(([2usize, 1, self.state_dim], self.c.clone()))
                .map_err(|e| e.to_string())?;
            let audio_input_name = if self.has_x_input { "x" } else { "input" };
            let outputs = self
                .session
                .run(ort::inputs![
                    audio_input_name => t_audio,
                    "sr" => t_sr,
                    "h" => t_h,
                    "c" => t_c
                ])
                .map_err(|e| e.to_string())?;

            let (_h_shape, out_h) = outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let (_c_shape, out_c) = outputs[2]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let h_len = self.h.len();
            if out_h.len() >= h_len {
                self.h.copy_from_slice(&out_h[..h_len]);
            }
            let c_len = self.c.len();
            if out_c.len() >= c_len {
                self.c.copy_from_slice(&out_c[..c_len]);
            }
            let (_p_shape, p_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            p_data.first().copied().unwrap_or(0.0)
        };

        Ok(prob >= 0.40)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc as std_mpsc;
    use std::time::Duration;
    use voicetrans_core::error::CoreError;
    use voicetrans_core::nmt::engine::{TextEngine, TranslateMode};
    use voicetrans_core::nmt::translator::{EngineLoader, LangEngineState, NmtTranslator};

    /// Prefixes the text with the language; fails on "boom".
    struct FakeEngine(SourceLang);

    impl TextEngine for FakeEngine {
        fn translate(&mut self, text: &str, mode: TranslateMode) -> Result<String, CoreError> {
            if text == "boom" {
                return Err(CoreError::Inference("boom".into()));
            }
            match mode {
                TranslateMode::Final => Ok(format!("vi[{}]:{text}", self.0.code())),
                TranslateMode::Draft => Ok(format!("draft[{}]:{text}", self.0.code())),
            }
        }
    }

    fn fake_loader() -> EngineLoader {
        Arc::new(|lang| Ok(Box::new(FakeEngine(lang)) as Box<dyn TextEngine>))
    }

    fn recv_translated(rx: &std_mpsc::Receiver<PipelineEvent>) -> (i64, Result<String, String>) {
        loop {
            match rx.recv_timeout(Duration::from_secs(5)).expect("a Translated event") {
                PipelineEvent::Translated { id, result } => return (id, result),
                _ => continue,
            }
        }
    }

    #[test]
    fn worker_translates_in_order_and_reports_errors() {
        let translator = NmtTranslator::new(fake_loader(), Duration::from_secs(60), None);
        let (req_tx, req_rx) = std_mpsc::channel();
        let (ev_tx, ev_rx) = std_mpsc::channel();
        let handle = spawn_translation_worker(translator, req_rx, Drafts::default(), ev_tx, || {});

        req_tx.send((1, "你好".to_string(), SourceLang::Zh)).unwrap();
        req_tx.send((2, "hello".to_string(), SourceLang::En)).unwrap();
        req_tx.send((3, "boom".to_string(), SourceLang::En)).unwrap();

        assert_eq!(recv_translated(&ev_rx), (1, Ok("vi[ZH]:你好".to_string())));
        assert_eq!(recv_translated(&ev_rx), (2, Ok("vi[EN]:hello".to_string())));
        let (id, result) = recv_translated(&ev_rx);
        assert_eq!(id, 3);
        assert!(result.unwrap_err().contains("boom"));

        drop(req_tx);
        handle.join().unwrap();
    }

    #[test]
    fn should_draft_follows_android() {
        // English: 3 words to start, then every 2 new words.
        assert!(!should_draft("hello there", None, SourceLang::En));
        assert!(should_draft("hello there friend", None, SourceLang::En));
        assert!(!should_draft("hello there friend how", Some("hello there friend"), SourceLang::En));
        assert!(should_draft("hello there friend how are", Some("hello there friend"), SourceLang::En));
        // Chinese: 4 characters to start, then every 3 new ones.
        assert!(!should_draft("今天天", None, SourceLang::Zh));
        assert!(should_draft("今天天气", None, SourceLang::Zh));
        assert!(!should_draft("今天天气很好", Some("今天天气"), SourceLang::Zh));
        assert!(should_draft("今天天气非常好", Some("今天天气"), SourceLang::Zh));
        assert!(!should_draft("   ", None, SourceLang::Zh));
        assert!(!should_draft("今日は", None, SourceLang::Ja));
        assert!(should_draft("今日はい", None, SourceLang::Ja));
    }

    fn recv_draft(rx: &std_mpsc::Receiver<PipelineEvent>) -> String {
        loop {
            match rx.recv_timeout(Duration::from_secs(5)).expect("a DraftTranslated event") {
                PipelineEvent::DraftTranslated(t) => return t,
                _ => continue,
            }
        }
    }

    #[test]
    fn worker_translates_the_latest_draft_in_draft_mode() {
        let translator = NmtTranslator::new(fake_loader(), Duration::from_secs(60), None);
        let (req_tx, req_rx) = std_mpsc::channel::<TranslationRequest>();
        let (ev_tx, ev_rx) = std_mpsc::channel();
        let drafts = Drafts::default();
        let handle = spawn_translation_worker(translator, req_rx, drafts.clone(), ev_tx, || {});

        drafts.offer("今天天气".to_string(), SourceLang::Zh);
        assert_eq!(recv_draft(&ev_rx), "draft[ZH]:今天天气");

        drop(req_tx);
        handle.join().unwrap();
    }

    #[test]
    fn a_final_sentence_discards_its_pending_draft() {
        let translator = NmtTranslator::new(fake_loader(), Duration::from_secs(60), None);
        let drafts = Drafts::default();
        // Offered, then the sentence ends before the worker gets to it: the draft is dropped, never shown.
        drafts.offer("今天天气".to_string(), SourceLang::Zh);
        drafts.end_sentence();
        let (req_tx, req_rx) = std_mpsc::channel::<TranslationRequest>();
        let (ev_tx, ev_rx) = std_mpsc::channel();
        let handle = spawn_translation_worker(translator, req_rx, drafts.clone(), ev_tx, || {});
        req_tx.send((1, "今天天气很好".to_string(), SourceLang::Zh)).unwrap();
        assert_eq!(recv_translated(&ev_rx), (1, Ok("vi[ZH]:今天天气很好".to_string())));
        drop(req_tx);
        handle.join().unwrap();
        assert!(
            !ev_rx.try_iter().any(|e| matches!(e, PipelineEvent::DraftTranslated(_))),
            "no draft after the sentence ended"
        );
    }

    #[test]
    fn worker_reports_a_failed_model_load() {
        let loader: EngineLoader =
            Arc::new(|_| Err(CoreError::ModelFiles("nmt/hachimi-zh-vi/meta.json: missing".into())));
        let translator = NmtTranslator::new(loader, Duration::from_secs(60), None);
        let (req_tx, req_rx) = std_mpsc::channel();
        let (ev_tx, ev_rx) = std_mpsc::channel();
        let handle = spawn_translation_worker(translator, req_rx, Drafts::default(), ev_tx, || {});
        req_tx.send((7, "你好".to_string(), SourceLang::Zh)).unwrap();
        let (id, result) = recv_translated(&ev_rx);
        assert_eq!(id, 7);
        assert!(result.unwrap_err().contains("meta.json"));
        drop(req_tx);
        handle.join().unwrap();
    }

    /// The ASR thread hands sentences to the worker and goes on: enqueueing never waits for a translation.
    #[test]
    fn enqueue_never_waits_for_a_slow_translation() {
        struct Gate(Arc<Mutex<()>>);
        impl TextEngine for Gate {
            fn translate(&mut self, text: &str, _: TranslateMode) -> Result<String, CoreError> {
                let _wait = self.0.lock().unwrap();
                Ok(text.to_string())
            }
        }
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().unwrap();
        let g = gate.clone();
        let loader: EngineLoader = Arc::new(move |_| Ok(Box::new(Gate(g.clone())) as Box<dyn TextEngine>));
        let translator = NmtTranslator::new(loader, Duration::from_secs(60), None);
        let (req_tx, req_rx) = std_mpsc::channel();
        let (ev_tx, ev_rx) = std_mpsc::channel();
        let handle = spawn_translation_worker(translator, req_rx, Drafts::default(), ev_tx, || {});

        let start = std::time::Instant::now();
        for id in 0..20 {
            req_tx.send((id, format!("s{id}"), SourceLang::En)).unwrap();
        }
        assert!(start.elapsed() < Duration::from_millis(200));
        assert!(ev_rx.recv_timeout(Duration::from_millis(100)).is_err(), "nothing translated yet");

        drop(held);
        for id in 0..20 {
            assert_eq!(recv_translated(&ev_rx), (id, Ok(format!("s{id}"))));
        }
        drop(req_tx);
        handle.join().unwrap();
    }

    #[test]
    fn loading_listener_reports_the_loading_language() {
        let (ev_tx, ev_rx) = std_mpsc::channel();
        let listener = loading_listener(ev_tx, Arc::new(|| {}));
        let loading = |rx: &std_mpsc::Receiver<PipelineEvent>| match rx.try_recv() {
            Ok(PipelineEvent::LoadingModel(l)) => l,
            other => panic!("expected LoadingModel, got {other:?}"),
        };

        listener(SourceLang::Zh, LangEngineState::Loading);
        assert_eq!(loading(&ev_rx), Some(SourceLang::Zh));
        listener(SourceLang::En, LangEngineState::Loading);
        assert!(loading(&ev_rx).is_some());
        listener(SourceLang::Zh, LangEngineState::Ready);
        assert_eq!(loading(&ev_rx), Some(SourceLang::En), "English is still loading");
        listener(SourceLang::En, LangEngineState::Failed("x".into()));
        assert_eq!(loading(&ev_rx), None);
    }

    /// The desktop's real offline path, headless: ONNX Runtime and the models as the app resolves them
    /// (override with `VOICETRANS_ORT_LIB` / `VOICETRANS_MODELS_DIR`), one Chinese and one English sentence.
    #[test]
    #[ignore = "needs the nmt models and ONNX Runtime (VOICETRANS_MODELS_DIR, VOICETRANS_ORT_LIB)"]
    fn offline_translation_end_to_end() {
        use std::path::PathBuf;
        let models_dir = std::env::var_os("VOICETRANS_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(model_manager::resolve_models_dir);
        let ort_lib = std::env::var_os("VOICETRANS_ORT_LIB")
            .map(PathBuf::from)
            .unwrap_or_else(|| model_manager::resolve_ort_lib_path(&models_dir));
        eprintln!("models: {}\nORT: {}", models_dir.display(), ort_lib.display());
        assert!(model_manager::missing_nmt_files(&models_dir).is_empty());

        let env = runtime::init(&ort_lib).expect("ONNX Runtime loads");
        let (ev_tx, ev_rx) = std_mpsc::channel();
        let translator = NmtTranslator::new(
            onnx_loader(env, models_dir),
            DEFAULT_IDLE_UNLOAD,
            Some(loading_listener(ev_tx.clone(), Arc::new(|| {}))),
        );
        let (req_tx, req_rx) = std_mpsc::channel();
        let handle = spawn_translation_worker(translator, req_rx, Drafts::default(), ev_tx, || {});
        let sentences = [
            (1, "今天天气很好，我们去公园散步吧。", SourceLang::Zh),
            (2, "The weather is nice today, let's go for a walk in the park.", SourceLang::En),
        ];
        let start = std::time::Instant::now();
        for (id, text, lang) in sentences {
            req_tx.send((id, text.to_string(), lang)).unwrap();
        }
        drop(req_tx);

        let mut loading = Vec::new();
        let mut done = Vec::new();
        while done.len() < sentences.len() {
            match ev_rx.recv_timeout(Duration::from_secs(120)).expect("an event") {
                PipelineEvent::LoadingModel(l) => loading.push(l),
                PipelineEvent::Translated { id, result } => {
                    let text = result.expect("translates");
                    eprintln!("[{id}] {:?} -> {text} ({:?})", sentences[id as usize - 1].1, start.elapsed());
                    assert!(!text.trim().is_empty());
                    done.push(id);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(done, vec![1, 2]);
        assert!(loading.contains(&Some(SourceLang::Zh)) && loading.contains(&Some(SourceLang::En)));
        handle.join().unwrap();
    }

    #[test]
    fn the_noise_filter_can_be_switched_without_losing_audio() {
        let audio: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.17).sin() * 0.3).collect();
        let (mut filter, mut out) = (NoiseFilter::default(), ProcessedAudio::default());
        filter.feed(&audio, false, &mut out);
        assert!(out.speech == audio && out.for_vad == audio, "off: the audio passes untouched");

        // On: the denoiser runs. Off again: its tail comes first, then the untouched audio.
        let (mut on, mut off) = (ProcessedAudio::default(), ProcessedAudio::default());
        filter.feed(&audio, true, &mut on);
        filter.feed(&audio, false, &mut off);
        let mut denoiser = Denoiser::new();
        assert!(on == denoiser.process_split(&audio));
        assert!(on.speech != on.for_vad, "the VAD gets its own version");
        let tail = denoiser.flush();
        assert!(off.speech == [tail.speech, audio.clone()].concat());
        assert!(off.for_vad == [tail.for_vad, audio.clone()].concat());

        // On again: nothing is left of the earlier audio.
        let mut again = ProcessedAudio::default();
        filter.feed(&audio, true, &mut again);
        assert!(again == on);
    }

    #[test]
    fn utterance_ids_never_repeat_across_sessions() {
        // Two sessions (threads) drawing ids at the same time, then a later one.
        let draw = || std::thread::spawn(|| (0..1000).map(|_| next_utterance_id()).collect::<Vec<_>>());
        let (a, b) = (draw(), draw());
        let mut ids: Vec<i64> = a.join().unwrap().into_iter().chain(b.join().unwrap()).collect();
        let later = next_utterance_id();
        assert!(ids.iter().all(|&id| id < later && id >= 1));
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 2000, "an id was handed out twice");
    }

    #[test]
    fn no_network_translation_code() {
        let src = include_str!("pipeline.rs");
        // Built with concat! so this test's own text does not match.
        for needle in [
            concat!("google", "apis"),
            concat!("ureq", "::"),
            concat!("native", "_tls"),
            concat!("https", "://"),
        ] {
            assert!(!src.contains(needle), "pipeline.rs still contains {needle:?}");
        }
    }
}
