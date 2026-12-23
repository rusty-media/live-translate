//! SenseVoice (sherpa-onnx offline recognizer) through the sherpa-onnx C API, loaded with `libloading`.
//!
//! The `#[repr(C)]` structs mirror `sherpa-onnx/c-api/c-api.h` of sherpa-onnx **v2.0.1** (the version
//! `model_manager` downloads). Only `sense_voice`, `tokens`, `num_threads`, `provider`, `feat_config` and
//! `decoding_method` are set; everything else stays zeroed, as the header asks. The layout test at the bottom
//! checks sizes and offsets against values printed by a C program compiled with that header, so a sherpa
//! upgrade that changes the struct fails the test instead of corrupting memory.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::path::Path;

type P = *const c_char;

#[repr(C)]
struct FeatureConfig {
    sample_rate: i32,
    feature_dim: i32,
}

#[repr(C)]
struct Transducer {
    encoder: P,
    decoder: P,
    joiner: P,
}

#[repr(C)]
struct OneModel {
    model: P,
}

#[repr(C)]
struct Whisper {
    encoder: P,
    decoder: P,
    language: P,
    task: P,
    tail_paddings: i32,
    enable_token_timestamps: i32,
    enable_segment_timestamps: i32,
}

#[repr(C)]
struct SenseVoice {
    model: P,
    language: P,
    use_itn: i32,
}

#[repr(C)]
struct Moonshine {
    preprocessor: P,
    encoder: P,
    uncached_decoder: P,
    cached_decoder: P,
    merged_decoder: P,
}

#[repr(C)]
struct EncDec {
    encoder: P,
    decoder: P,
}

#[repr(C)]
struct Canary {
    encoder: P,
    decoder: P,
    src_lang: P,
    tgt_lang: P,
    use_pnc: i32,
}

#[repr(C)]
struct FunAsrNano {
    encoder_adaptor: P,
    llm: P,
    embedding: P,
    tokenizer: P,
    system_prompt: P,
    user_prompt: P,
    max_new_tokens: i32,
    temperature: f32,
    top_p: f32,
    seed: i32,
    language: P,
    itn: i32,
    hotwords: P,
}

#[repr(C)]
struct Qwen3Asr {
    conv_frontend: P,
    encoder: P,
    decoder: P,
    tokenizer: P,
    max_total_len: i32,
    max_new_tokens: i32,
    temperature: f32,
    top_p: f32,
    seed: i32,
    hotwords: P,
}

#[repr(C)]
struct CohereTranscribe {
    encoder: P,
    decoder: P,
    language: P,
    use_punct: i32,
    use_itn: i32,
}

#[repr(C)]
struct OfflineModelConfig {
    transducer: Transducer,
    paraformer: OneModel,
    nemo_ctc: OneModel,
    whisper: Whisper,
    tdnn: OneModel,
    tokens: P,
    num_threads: i32,
    debug: i32,
    provider: P,
    model_type: P,
    modeling_unit: P,
    bpe_vocab: P,
    telespeech_ctc: P,
    sense_voice: SenseVoice,
    moonshine: Moonshine,
    fire_red_asr: EncDec,
    dolphin: OneModel,
    zipformer_ctc: OneModel,
    canary: Canary,
    wenet_ctc: OneModel,
    omnilingual: OneModel,
    medasr: OneModel,
    funasr_nano: FunAsrNano,
    fire_red_asr_ctc: OneModel,
    qwen3_asr: Qwen3Asr,
    cohere_transcribe: CohereTranscribe,
}

#[repr(C)]
struct LmConfig {
    model: P,
    scale: f32,
}

#[repr(C)]
struct HomophoneReplacer {
    dict_dir: P,
    lexicon: P,
    rule_fsts: P,
}

#[repr(C)]
struct CtcFstDecoder {
    graph: P,
    max_active: i32,
}

#[repr(C)]
struct OfflineRecognizerConfig {
    feat_config: FeatureConfig,
    model_config: OfflineModelConfig,
    lm_config: LmConfig,
    decoding_method: P,
    max_active_paths: i32,
    hotwords_file: P,
    hotwords_score: f32,
    rule_fsts: P,
    rule_fars: P,
    blank_penalty: f32,
    hr: HomophoneReplacer,
    ctc_fst_decoder_config: CtcFstDecoder,
}

/// Only the first field is read.
#[repr(C)]
struct OfflineRecognizerResult {
    text: P,
}

type FnCreateRecognizer = unsafe extern "C" fn(*const OfflineRecognizerConfig) -> *const c_void;
type FnDestroyRecognizer = unsafe extern "C" fn(*const c_void);
type FnCreateStream = unsafe extern "C" fn(*const c_void) -> *const c_void;
type FnDestroyStream = unsafe extern "C" fn(*const c_void);
type FnAcceptWaveform = unsafe extern "C" fn(*const c_void, i32, *const f32, i32);
type FnDecode = unsafe extern "C" fn(*const c_void, *const c_void);
type FnGetResult = unsafe extern "C" fn(*const c_void) -> *const OfflineRecognizerResult;
type FnDestroyResult = unsafe extern "C" fn(*const OfflineRecognizerResult);

pub const SAMPLE_RATE: i32 = 16_000;

/// A SenseVoice recognizer. Not thread-safe: use it from one thread.
pub struct SherpaSenseVoice {
    _lib: libloading::Library,
    recognizer: *const c_void,
    destroy_recognizer: FnDestroyRecognizer,
    create_stream: FnCreateStream,
    destroy_stream: FnDestroyStream,
    accept_waveform: FnAcceptWaveform,
    decode: FnDecode,
    get_result: FnGetResult,
    destroy_result: FnDestroyResult,
}

// The recognizer is created and used on the ASR thread only; it is moved there once.
unsafe impl Send for SherpaSenseVoice {}

fn c_path(p: &Path) -> Result<CString, String> {
    CString::new(p.to_string_lossy().as_bytes()).map_err(|e| e.to_string())
}

impl SherpaSenseVoice {
    /// Loads sherpa-onnx from `lib_path` and creates the recognizer from `model` (`model.int8.onnx`) and
    /// `tokens` (`tokens.txt`). `language` is "" (auto), "en" or "zh". Inverse text normalization is on
    /// (cased, punctuated text with digits).
    pub fn load(
        lib_path: &Path,
        model: &Path,
        tokens: &Path,
        language: &str,
        num_threads: i32,
    ) -> Result<Self, String> {
        for f in [model, tokens] {
            if !f.is_file() {
                return Err(format!("missing {}", f.display()));
            }
        }
        let lib = unsafe { libloading::Library::new(lib_path) }
            .map_err(|e| format!("load {}: {e}", lib_path.display()))?;
        macro_rules! sym {
            ($name:literal, $t:ty) => {
                *unsafe { lib.get::<$t>($name) }
                    .map_err(|e| format!("{}: {e}", String::from_utf8_lossy($name)))?
            };
        }
        let create_recognizer: FnCreateRecognizer = sym!(b"SherpaOnnxCreateOfflineRecognizer", FnCreateRecognizer);
        let destroy_recognizer: FnDestroyRecognizer =
            sym!(b"SherpaOnnxDestroyOfflineRecognizer", FnDestroyRecognizer);
        let create_stream: FnCreateStream = sym!(b"SherpaOnnxCreateOfflineStream", FnCreateStream);
        let destroy_stream: FnDestroyStream = sym!(b"SherpaOnnxDestroyOfflineStream", FnDestroyStream);
        let accept_waveform: FnAcceptWaveform = sym!(b"SherpaOnnxAcceptWaveformOffline", FnAcceptWaveform);
        let decode: FnDecode = sym!(b"SherpaOnnxDecodeOfflineStream", FnDecode);
        let get_result: FnGetResult = sym!(b"SherpaOnnxGetOfflineStreamResult", FnGetResult);
        let destroy_result: FnDestroyResult =
            sym!(b"SherpaOnnxDestroyOfflineRecognizerResult", FnDestroyResult);

        let c_model = c_path(model)?;
        let c_tokens = c_path(tokens)?;
        let c_lang = CString::new(language).map_err(|e| e.to_string())?;
        let c_provider = CString::new("cpu").unwrap();
        let c_method = CString::new("greedy_search").unwrap();
        // SAFETY: all fields are pointers, integers or floats; zero is the documented "unset" value.
        let mut config: OfflineRecognizerConfig = unsafe { std::mem::zeroed() };
        config.feat_config = FeatureConfig { sample_rate: SAMPLE_RATE, feature_dim: 80 };
        config.model_config.sense_voice = SenseVoice {
            model: c_model.as_ptr(),
            language: c_lang.as_ptr(),
            use_itn: 1,
        };
        config.model_config.tokens = c_tokens.as_ptr();
        config.model_config.num_threads = num_threads;
        config.model_config.provider = c_provider.as_ptr();
        config.decoding_method = c_method.as_ptr();
        // The CStrings live until the end of this function; sherpa copies the strings it keeps.
        let recognizer = unsafe { create_recognizer(&config) };
        if recognizer.is_null() {
            return Err("SherpaOnnxCreateOfflineRecognizer failed (bad model files?)".to_string());
        }
        Ok(SherpaSenseVoice {
            _lib: lib,
            recognizer,
            destroy_recognizer,
            create_stream,
            destroy_stream,
            accept_waveform,
            decode,
            get_result,
            destroy_result,
        })
    }

    /// Decodes one segment of 16 kHz mono samples in [-1, 1] and returns the trimmed text.
    pub fn decode(&self, samples: &[f32]) -> String {
        if samples.is_empty() {
            return String::new();
        }
        unsafe {
            let stream = (self.create_stream)(self.recognizer);
            if stream.is_null() {
                return String::new();
            }
            (self.accept_waveform)(stream, SAMPLE_RATE, samples.as_ptr(), samples.len() as i32);
            (self.decode)(self.recognizer, stream);
            let result = (self.get_result)(stream);
            let text = if result.is_null() || (*result).text.is_null() {
                String::new()
            } else {
                CStr::from_ptr((*result).text).to_string_lossy().trim().to_string()
            };
            if !result.is_null() {
                (self.destroy_result)(result);
            }
            (self.destroy_stream)(stream);
            text
        }
    }
}

impl Drop for SherpaSenseVoice {
    fn drop(&mut self) {
        unsafe { (self.destroy_recognizer)(self.recognizer) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    /// Values printed by a C program compiled against sherpa-onnx v2.0.1 `c-api.h` (64-bit).
    #[test]
    fn layout_matches_sherpa_v2_0_1_header() {
        assert_eq!(size_of::<OfflineRecognizerConfig>(), 624);
        assert_eq!(align_of::<OfflineRecognizerConfig>(), 8);
        assert_eq!(offset_of!(OfflineRecognizerConfig, model_config), 8);
        assert_eq!(size_of::<OfflineModelConfig>(), 504);
        assert_eq!(offset_of!(OfflineModelConfig, tokens), 96);
        assert_eq!(offset_of!(OfflineModelConfig, num_threads), 104);
        assert_eq!(offset_of!(OfflineModelConfig, provider), 112);
        assert_eq!(offset_of!(OfflineModelConfig, sense_voice), 152);
        assert_eq!(offset_of!(OfflineRecognizerConfig, lm_config), 512);
        assert_eq!(offset_of!(OfflineRecognizerConfig, decoding_method), 528);
        assert_eq!(offset_of!(OfflineRecognizerConfig, hr), 584);
        assert_eq!(offset_of!(OfflineRecognizerResult, text), 0);
    }

    /// Reads a 16 kHz mono PCM16 WAV (the repo's test clips) into floats.
    fn read_wav(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        let data = bytes.windows(4).position(|w| w == b"data").expect("data chunk") + 8;
        bytes[data..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
    }

    /// Real decode through sherpa-onnx v2.0.1: `VOICETRANS_SHERPA_LIB` = path to `libsherpa-onnx-c-api`,
    /// `VOICETRANS_MODELS_DIR` = models folder with `asr-sv/`. Feeds EN clip, silence, ZH clip through the
    /// shared segmenter (energy VAD is enough for these clean clips) and checks one Final per sentence.
    #[test]
    #[ignore]
    fn decodes_test_clips_through_segmenter() {
        use voicetrans_core::segmenter::{SegmentEvent, Segmenter, SegmenterConfig};
        let lib = std::env::var("VOICETRANS_SHERPA_LIB").expect("VOICETRANS_SHERPA_LIB");
        let models = std::path::PathBuf::from(std::env::var("VOICETRANS_MODELS_DIR").expect("VOICETRANS_MODELS_DIR"));
        let asr = SherpaSenseVoice::load(
            Path::new(&lib),
            &models.join(crate::model_manager::ASR_MODEL),
            &models.join(crate::model_manager::ASR_TOKENS),
            "",
            2,
        )
        .expect("load");
        let wavs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../app/src/androidTest/assets/wav");
        let silence = vec![0.0f32; 16_000];
        let mut audio = silence.clone();
        audio.extend(read_wav(&wavs.join("en_good_morning.wav")));
        audio.extend(&silence);
        audio.extend(read_wav(&wavs.join("zh_zaoshanghao.wav")));
        audio.extend(&silence);

        let mut seg = Segmenter::new(SegmenterConfig::default());
        let mut finals = Vec::new();
        for frame in audio.chunks(512) {
            let rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
            if let Some(SegmentEvent::Final { samples, .. }) = seg.push(frame, rms > 0.01) {
                let t = std::time::Instant::now();
                let text = asr.decode(&samples);
                eprintln!("final {:.2}s audio -> {:?} in {:?}", samples.len() as f32 / 16_000.0, text, t.elapsed());
                finals.push(text);
            }
        }
        assert_eq!(finals.len(), 2, "{finals:?}");
        assert!(finals[0].to_lowercase().contains("good morning"), "{finals:?}");
        assert!(finals[1].contains("早上好"), "{finals:?}");
    }
}
