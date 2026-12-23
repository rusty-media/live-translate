//! Encoder + merged decoder (with KV cache) run through ONNX Runtime (port of `Seq2SeqEngine.kt`).
//!
//! The encoder runs once per sentence. The merged decoder (`decoder_model_merged.onnx`, Hugging Face Optimum export)
//! takes `use_cache_branch = false` and dummy one-position past tensors on the first step, then its own `present.*`
//! outputs. The self-attention cache stays in ONNX Runtime's own tensors: it is fed straight back when every beam
//! continues the beam at its own index (always, when greedy) and copied only when beams are reordered. The
//! cross-attention cache is captured once, from the first step. What depends only on the beam count (that cache,
//! the encoder output and its mask) is repeated once per beam count, not per step.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use ort::environment::Environment;
use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::{DynValue, Tensor};

use crate::error::CoreError;

use super::beam::{beam_search, StepScorer};
use super::meta::NmtMeta;

pub const ENCODER_FILE: &str = "encoder_model.onnx";
pub const DECODER_FILE: &str = "decoder_model_merged.onnx";

pub struct Seq2SeqEngine {
    encoder: Session,
    decoder: Session,
    meta: NmtMeta,
    names: CacheNames,
}

/// The decoder's cache tensor names, two per layer (key, value), built once instead of on every step.
struct CacheNames {
    past_self: Vec<String>,
    past_cross: Vec<String>,
    present_self: Vec<String>,
    present_cross: Vec<String>,
}

impl CacheNames {
    fn new(layers: usize) -> Self {
        let names = |prefix: &str, side: &str| -> Vec<String> {
            (0..layers)
                .flat_map(|l| ["key", "value"].map(|part| format!("{prefix}.{l}.{side}.{part}")))
                .collect()
        };
        CacheNames {
            past_self: names("past_key_values", "decoder"),
            past_cross: names("past_key_values", "encoder"),
            present_self: names("present", "decoder"),
            present_cross: names("present", "encoder"),
        }
    }
}

impl Seq2SeqEngine {
    /// Opens `encoder_model.onnx` and `decoder_model_merged.onnx` in `dir`.
    pub fn load(
        env: &Arc<Environment>,
        dir: &Path,
        meta: NmtMeta,
        intra_threads: usize,
    ) -> Result<Self, CoreError> {
        let encoder = open_session(env, &dir.join(ENCODER_FILE), intra_threads)?;
        let decoder = open_session(env, &dir.join(DECODER_FILE), intra_threads)?;
        let names = CacheNames::new(meta.num_layers);
        Ok(Seq2SeqEngine {
            encoder,
            decoder,
            meta,
            names,
        })
    }

    pub fn meta(&self) -> &NmtMeta {
        &self.meta
    }

    /// Translates encoder input ids into output ids (ending with eos when the model emitted it).
    pub fn generate(
        &mut self,
        input: &[i64],
        beams: usize,
        max_new_tokens: usize,
    ) -> Result<Vec<i64>, CoreError> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let (enc_hidden, hidden_dim) = self.encode(input)?;
        let mut scorer = DecoderScorer {
            decoder: &mut self.decoder,
            meta: &self.meta,
            enc_hidden: &enc_hidden,
            enc_len: input.len(),
            hidden_dim,
            names: &self.names,
            prev_beams: Vec::new(),
            self_cache: Vec::new(),
            self_len: 0,
            cross_cache: Vec::new(),
            batch_inputs: None,
        };
        beam_search(&mut scorer, &self.meta, beams, max_new_tokens)
    }

    /// Runs the encoder; returns `last_hidden_state` (batch 1) and its hidden size.
    fn encode(&mut self, input: &[i64]) -> Result<(Vec<f32>, usize), CoreError> {
        let n = input.len();
        let ids = Tensor::from_array(([1usize, n], input.to_vec())).map_err(inference)?;
        let mask = Tensor::from_array(([1usize, n], vec![1i64; n])).map_err(inference)?;
        let outputs = self
            .encoder
            .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
            .map_err(inference)?;
        let (shape, data) = extract(&outputs, "last_hidden_state")?;
        if shape.len() != 3 || shape[0] != 1 || shape[1] != n as i64 || shape[2] <= 0 {
            return Err(CoreError::Inference(format!(
                "last_hidden_state has shape {shape:?}, expected [1, {n}, H]"
            )));
        }
        let hidden = shape[2] as usize;
        if data.len() != n * hidden {
            return Err(CoreError::Inference(format!(
                "last_hidden_state has {} values for {shape:?}",
                data.len()
            )));
        }
        Ok((data.to_vec(), hidden))
    }
}

/// Nodes run one after another (the default), so only the intra-op pool matters. Its threads spin while waiting for
/// work inside a `run`, but not once it returns: otherwise the encoder's threads would burn a core during decoding and
/// the decoder's while the search picks tokens and after the last one. Same speed, 36% less CPU time for Chinese and
/// 18% less for English (M1, 2026-12-24). Measured without gain: no memory pattern, 3 threads.
fn open_session(
    env: &Arc<Environment>,
    path: &Path,
    intra_threads: usize,
) -> Result<Session, CoreError> {
    if !path.is_file() {
        return Err(CoreError::ModelFiles(format!("missing {}", path.display())));
    }
    let runtime = |e: ort::Error| CoreError::Runtime(format!("{}: {e}", path.display()));
    Session::builder(env)
        .map_err(runtime)?
        .with_intra_threads(intra_threads)
        .map_err(|e| runtime(e.into()))?
        .with_config_entry("session.force_spinning_stop", "1")
        .map_err(|e| runtime(e.into()))?
        .commit_from_file(path)
        .map_err(runtime)
}

fn inference(e: impl std::fmt::Display) -> CoreError {
    CoreError::Inference(e.to_string())
}

fn missing(name: &str) -> CoreError {
    CoreError::Inference(format!("decoder output {name} missing"))
}

/// Shape and values of a float tensor.
fn floats<'v>(name: &str, value: &'v DynValue) -> Result<(&'v [i64], &'v [f32]), CoreError> {
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| CoreError::Inference(format!("{name}: {e}")))?;
    Ok((shape, data))
}

/// Shape and values of a float output.
fn extract<'a>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
) -> Result<(&'a [i64], &'a [f32]), CoreError> {
    floats(name, outputs.get(name).ok_or_else(|| missing(name))?)
}

/// Takes a `[batch, heads, len, head_dim]` cache tensor out of `outputs` without copying it, and returns it with
/// its `len`.
fn take_cache(
    outputs: &mut SessionOutputs<'_>,
    name: &str,
    batch: usize,
    meta: &NmtMeta,
) -> Result<(DynValue, usize), CoreError> {
    let value = outputs.remove(name).ok_or_else(|| missing(name))?;
    let (shape, data) = floats(name, &value)?;
    let ok = shape.len() == 4
        && shape[0] == batch as i64
        && shape[1] == meta.num_heads as i64
        && shape[3] == meta.head_dim as i64
        && shape[2] >= 0
        && data.len() == batch * meta.num_heads * shape[2] as usize * meta.head_dim;
    if !ok {
        return Err(CoreError::Inference(format!(
            "{name} has shape {shape:?} ({} values), expected [{batch}, {}, L, {}]",
            data.len(),
            meta.num_heads,
            meta.head_dim
        )));
    }
    let len = shape[2] as usize;
    Ok((value, len))
}

/// Rows `rows` of `data` (each `stride` values long), back to back.
fn gather_rows(data: &[f32], stride: usize, rows: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * stride);
    for &r in rows {
        out.extend_from_slice(&data[r * stride..(r + 1) * stride]);
    }
    out
}

/// Parent beam (index into `prev_beams`) of each hypothesis, found by its prefix.
fn parents(prev_beams: &[Vec<i64>], beam_tokens: &[Vec<i64>]) -> Vec<usize> {
    if prev_beams.len() == 1 {
        return vec![0; beam_tokens.len()];
    }
    beam_tokens
        .iter()
        .map(|t| {
            let prefix = &t[..t.len().saturating_sub(1)];
            prev_beams
                .iter()
                .position(|p| p.as_slice() == prefix)
                .unwrap_or(0)
        })
        .collect()
}

/// True when the cached rows already are the ones the next step needs, in order, so they can be reused as they are.
fn keeps_order(parents: &[usize], prev_batch: usize) -> bool {
    parents.len() == prev_batch && parents.iter().enumerate().all(|(i, &p)| i == p)
}

/// Decoder inputs that depend only on the number of beams.
struct BatchInputs {
    batch: usize,
    mask: Tensor<i64>,
    enc_hidden: Tensor<f32>,
    /// The cross-attention cache repeated for `batch` beams. Empty when `batch` is 1 (`cross_cache` is used as it
    /// is) and on the first step (there is none yet).
    cross: Vec<Tensor<f32>>,
}

/// Decoder state for one `generate` call. Cache tensors come in pairs per layer (key, value), like [`CacheNames`].
struct DecoderScorer<'a> {
    decoder: &'a mut Session,
    meta: &'a NmtMeta,
    names: &'a CacheNames,
    enc_hidden: &'a [f32],
    enc_len: usize,
    hidden_dim: usize,
    /// The beams of the previous step, in the batch order of `self_cache`. Empty before the first step.
    prev_beams: Vec<Vec<i64>>,
    /// `[prev_beams.len(), heads, self_len, head_dim]` each.
    self_cache: Vec<DynValue>,
    self_len: usize,
    /// `[1, heads, enc_len, head_dim]` each.
    cross_cache: Vec<DynValue>,
    batch_inputs: Option<BatchInputs>,
}

impl DecoderScorer<'_> {
    /// Builds [`BatchInputs`] for `batch`, unless the previous step had as many beams.
    fn ensure_batch_inputs(&mut self, batch: usize) -> Result<(), CoreError> {
        if matches!(&self.batch_inputs, Some(b) if b.batch == batch) {
            return Ok(());
        }
        let rows = vec![0; batch];
        let mask = Tensor::from_array(([batch, self.enc_len], vec![1i64; batch * self.enc_len]))
            .map_err(inference)?;
        let hidden = gather_rows(self.enc_hidden, self.enc_hidden.len(), &rows);
        let enc_hidden = Tensor::from_array(([batch, self.enc_len, self.hidden_dim], hidden))
            .map_err(inference)?;
        let mut cross = Vec::new();
        if batch > 1 {
            let shape = [batch, self.meta.num_heads, self.enc_len, self.meta.head_dim];
            for (name, value) in self.names.present_cross.iter().zip(&self.cross_cache) {
                let (_, one) = floats(name, value)?;
                let repeated = gather_rows(one, one.len(), &rows);
                cross.push(Tensor::from_array((shape, repeated)).map_err(inference)?);
            }
        }
        self.batch_inputs = Some(BatchInputs {
            batch,
            mask,
            enc_hidden,
            cross,
        });
        Ok(())
    }

    /// Puts the self-attention cache in the order of `beam_tokens`; copies it only if that order changed.
    fn reorder_self_cache(&mut self, beam_tokens: &[Vec<i64>]) -> Result<(), CoreError> {
        let parents = parents(&self.prev_beams, beam_tokens);
        if keeps_order(&parents, self.prev_beams.len()) {
            return Ok(());
        }
        let (heads, head_dim) = (self.meta.num_heads, self.meta.head_dim);
        let stride = heads * self.self_len * head_dim;
        let shape = [parents.len(), heads, self.self_len, head_dim];
        for (name, value) in self.names.present_self.iter().zip(&mut self.self_cache) {
            let gathered = gather_rows(floats(name, value)?.1, stride, &parents);
            *value = Tensor::from_array((shape, gathered))
                .map_err(inference)?
                .into_dyn();
        }
        Ok(())
    }
}

impl StepScorer for DecoderScorer<'_> {
    fn log_probs(&mut self, beam_tokens: &[Vec<i64>]) -> Result<Vec<Vec<f32>>, CoreError> {
        let mut flat = Vec::new();
        self.logits_into(beam_tokens, &mut flat)?;
        let vocab = flat.len() / beam_tokens.len();
        Ok(flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect())
    }

    fn logits_into(
        &mut self,
        beam_tokens: &[Vec<i64>],
        out: &mut Vec<f32>,
    ) -> Result<(), CoreError> {
        let batch = beam_tokens.len();
        if batch == 0 {
            return Err(CoreError::Internal("decoder step with no beams".into()));
        }
        let first = self.prev_beams.is_empty();
        if first && batch != 1 {
            return Err(CoreError::Internal(format!(
                "first decoder step with {batch} beams"
            )));
        }
        let (meta, names) = (self.meta, self.names);

        let last_ids = beam_tokens
            .iter()
            .map(|t| t.last().copied())
            .collect::<Option<Vec<i64>>>()
            .ok_or_else(|| CoreError::Internal("empty beam".into()))?;

        if !first {
            self.reorder_self_cache(beam_tokens)?;
        }
        self.ensure_batch_inputs(batch)?;
        let Some(fixed) = &self.batch_inputs else {
            return Err(CoreError::Internal("decoder batch inputs missing".into()));
        };

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(4 + names.past_self.len() + names.past_cross.len());
        let ids = Tensor::from_array(([batch, 1], last_ids)).map_err(inference)?;
        let use_cache = Tensor::from_array(([1usize], vec![!first])).map_err(inference)?;
        inputs.push(("input_ids".into(), ids.into()));
        inputs.push(("encoder_attention_mask".into(), (&fixed.mask).into()));
        inputs.push(("encoder_hidden_states".into(), (&fixed.enc_hidden).into()));
        inputs.push(("use_cache_branch".into(), use_cache.into()));

        if first {
            let (heads, head_dim) = (meta.num_heads, meta.head_dim);
            for name in &meta.past_input_names {
                let dummy = vec![0f32; heads * head_dim];
                let t = Tensor::from_array(([1usize, heads, 1, head_dim], dummy))
                    .map_err(inference)?;
                inputs.push((name.into(), t.into()));
            }
        } else {
            for (name, value) in names.past_self.iter().zip(&self.self_cache) {
                inputs.push((name.into(), value.into()));
            }
            if batch == 1 {
                for (name, value) in names.past_cross.iter().zip(&self.cross_cache) {
                    inputs.push((name.into(), value.into()));
                }
            } else {
                for (name, value) in names.past_cross.iter().zip(&fixed.cross) {
                    inputs.push((name.into(), value.into()));
                }
            }
        }

        let mut outputs = self.decoder.run(inputs).map_err(inference)?;

        let (_, logits) = extract(&outputs, "logits")?;
        if logits.is_empty() || logits.len() % batch != 0 {
            return Err(CoreError::Inference(format!(
                "logits has {} values for {batch} beams",
                logits.len()
            )));
        }
        out.clear();
        out.extend_from_slice(logits);

        let mut self_cache = Vec::with_capacity(names.present_self.len());
        let mut self_len = None;
        for name in &names.present_self {
            let (value, len) = take_cache(&mut outputs, name, batch, meta)?;
            if *self_len.get_or_insert(len) != len {
                return Err(CoreError::Inference(format!(
                    "{name} has length {len}, other layers {self_len:?}"
                )));
            }
            self_cache.push(value);
        }
        if first {
            for name in &names.present_cross {
                let (value, len) = take_cache(&mut outputs, name, 1, meta)?;
                if len != self.enc_len {
                    return Err(CoreError::Inference(format!(
                        "{name} has length {len}, encoder {}",
                        self.enc_len
                    )));
                }
                self.cross_cache.push(value);
            }
        }
        drop(outputs);

        self.self_cache = self_cache;
        self.self_len = self_len.unwrap_or(0);
        beam_tokens.clone_into(&mut self.prev_beams);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_names_pair_key_and_value_per_layer() {
        let n = CacheNames::new(2);
        assert_eq!(
            n.past_self,
            [
                "past_key_values.0.decoder.key",
                "past_key_values.0.decoder.value",
                "past_key_values.1.decoder.key",
                "past_key_values.1.decoder.value",
            ]
        );
        assert_eq!(n.past_cross[3], "past_key_values.1.encoder.value");
        assert_eq!(n.present_self[2], "present.1.decoder.key");
        assert_eq!(n.present_cross[1], "present.0.encoder.value");
    }

    #[test]
    fn cache_is_copied_only_when_beams_move() {
        let prev = vec![vec![0, 5], vec![0, 6]];
        let same = parents(&prev, &[vec![0, 5, 1], vec![0, 6, 1]]);
        assert_eq!(same, [0, 1]);
        assert!(keeps_order(&same, 2));

        let swapped = parents(&prev, &[vec![0, 6, 1], vec![0, 5, 1]]);
        assert_eq!(swapped, [1, 0]);
        assert!(!keeps_order(&swapped, 2));

        // One surviving parent, a beam lost, and the 1 -> n fan-out after the first step all need a copy.
        assert!(!keeps_order(&parents(&prev, &[vec![0, 5, 1], vec![0, 5, 2]]), 2));
        assert!(!keeps_order(&parents(&prev, &[vec![0, 5, 1]]), 2));
        assert!(!keeps_order(&parents(&[vec![0]], &[vec![0, 5], vec![0, 6]]), 1));
        // Greedy: always reused.
        assert!(keeps_order(&parents(&[vec![0]], &[vec![0, 5]]), 1));
    }

    #[test]
    fn gather_rows_picks_whole_rows_in_order() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(gather_rows(&data, 2, &[2, 0, 2]), [5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);
        assert!(gather_rows(&data, 0, &[0, 1]).is_empty());
    }
}
