//! One language's text engine: tokenizer + seq2seq model, loaded from one model folder ([`load_engine`]).

use std::path::Path;
use std::sync::Arc;

use ort::environment::Environment;

use crate::error::CoreError;

use super::marian::MarianTokenizer;
use super::meta::NmtMeta;
use super::seq2seq::Seq2SeqEngine;
use super::t5::T5Tokenizer;
use super::tokenizer::SubwordTokenizer;

/// ONNX Runtime intra-op threads per session, as on Android.
pub const INTRA_THREADS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TranslateMode {
    /// A finished sentence: 4 beams, at most 128 new tokens.
    Final,
    /// A live preview: greedy, at most 64 new tokens.
    Draft,
}

impl TranslateMode {
    /// `(beams, max_new_tokens)`.
    pub fn settings(self) -> (usize, usize) {
        match self {
            TranslateMode::Final => (4, 128),
            TranslateMode::Draft => (1, 64),
        }
    }
}

pub trait TextEngine: Send {
    fn translate(&mut self, text: &str, mode: TranslateMode) -> Result<String, CoreError>;
}

pub struct TextEngineImpl {
    tokenizer: Box<dyn SubwordTokenizer>,
    engine: Seq2SeqEngine,
    eos: i64,
}

impl TextEngineImpl {
    pub fn new(tokenizer: Box<dyn SubwordTokenizer>, engine: Seq2SeqEngine) -> Self {
        let eos = engine.meta().eos;
        TextEngineImpl {
            tokenizer,
            engine,
            eos,
        }
    }

    pub fn tokenizer(&self) -> &dyn SubwordTokenizer {
        self.tokenizer.as_ref()
    }

    pub fn engine(&self) -> &Seq2SeqEngine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut Seq2SeqEngine {
        &mut self.engine
    }
}

impl TextEngine for TextEngineImpl {
    fn translate(&mut self, text: &str, mode: TranslateMode) -> Result<String, CoreError> {
        // Empty or blank input has nothing to translate (the model would invent a sentence).
        if text.trim().is_empty() {
            return Ok(String::new());
        }
        let input = self.tokenizer.encode(text);
        let (beams, max_new_tokens) = mode.settings();
        let mut output = self.engine.generate(&input, beams, max_new_tokens)?;
        if output.last() == Some(&self.eos) {
            output.pop();
        }
        Ok(self.tokenizer.decode(&output))
    }
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, CoreError> {
    let p = dir.join(name);
    std::fs::read(&p).map_err(|e| CoreError::ModelFiles(format!("{}: {e}", p.display())))
}

fn read_text(dir: &Path, name: &str) -> Result<String, CoreError> {
    let p = dir.join(name);
    String::from_utf8(read(dir, name)?)
        .map_err(|e| CoreError::ModelFiles(format!("{}: {e}", p.display())))
}

fn read_meta(dir: &Path) -> Result<NmtMeta, CoreError> {
    NmtMeta::parse(&read_text(dir, "meta.json")?)
}

/// Marian / OPUS-MT family (Chinese: HachimiMT zh-vi, `nmt/hachimi-zh-vi`; Japanese: `nmt/opus-mt-ja-en`).
pub fn load_marian(env: &Arc<Environment>, dir: &Path) -> Result<TextEngineImpl, CoreError> {
    let meta = read_meta(dir)?;
    let tokenizer = MarianTokenizer::new(
        &read(dir, "source.spm")?,
        &read(dir, "target.spm")?,
        &read_text(dir, "vocab.json")?,
        &meta,
    )?;
    let engine = Seq2SeqEngine::load(env, dir, meta, INTRA_THREADS)?;
    Ok(TextEngineImpl::new(Box::new(tokenizer), engine))
}

/// T5 (VietAI envit5-translation): `spiece.model`, input prefixed with `en: `.
pub fn load_t5(env: &Arc<Environment>, dir: &Path) -> Result<TextEngineImpl, CoreError> {
    let meta = read_meta(dir)?;
    let tokenizer = T5Tokenizer::new(&read(dir, "spiece.model")?, &meta)?;
    let engine = Seq2SeqEngine::load(env, dir, meta, INTRA_THREADS)?;
    Ok(TextEngineImpl::new(Box::new(tokenizer), engine))
}

/// Loads whichever model family `dir` holds, recognised by its tokenizer file: `spiece.model` (T5) or
/// `source.spm` (Marian / OPUS-MT). Swapping a language's model is then a catalog change only.
pub fn load_engine(env: &Arc<Environment>, dir: &Path) -> Result<TextEngineImpl, CoreError> {
    if dir.join("spiece.model").is_file() {
        load_t5(env, dir)
    } else if dir.join("source.spm").is_file() {
        load_marian(env, dir)
    } else {
        Err(CoreError::ModelFiles(format!("{}: no tokenizer file (spiece.model or source.spm)", dir.display())))
    }
}
