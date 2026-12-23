//! Marian (OPUS-MT, HachimiMT) tokenizer: SentencePiece segmentation of the source side (unigram or BPE, as the model
//! says), ids from vocab.json
//! (port of `MarianTokenizer.kt`).

use std::collections::HashMap;

use crate::error::CoreError;

use super::meta::NmtMeta;
use super::spm::{byte_piece, join_pieces, SentencePieceModel};
use super::tokenizer::{normalize, SubwordTokenizer};

pub struct MarianTokenizer {
    src_sp: SentencePieceModel,
    vocab: HashMap<String, i64>,
    id_to_piece: HashMap<i64, String>,
    eos: i64,
    unk: i64,
    pad: i64,
}

impl MarianTokenizer {
    /// `target_spm` is accepted for interface parity with the Kotlin port and is not used.
    pub fn new(source_spm: &[u8], _target_spm: &[u8], vocab_json: &str, meta: &NmtMeta) -> Result<Self, CoreError> {
        let src_sp = SentencePieceModel::load(source_spm)?;
        let vocab: HashMap<String, i64> = serde_json::from_str(vocab_json)
            .map_err(|e| CoreError::ModelFiles(format!("vocab.json: {e}")))?;
        let id_to_piece = vocab.iter().map(|(k, &v)| (v, k.clone())).collect();
        Ok(MarianTokenizer { src_sp, vocab, id_to_piece, eos: meta.eos, unk: meta.unk, pad: meta.pad })
    }
}

impl SubwordTokenizer for MarianTokenizer {
    fn encode(&self, text: &str) -> Vec<i64> {
        if text.chars().all(char::is_whitespace) {
            return vec![self.eos];
        }
        let pieces = self.src_sp.pieces_of(&normalize(text));

        let unk_id = self.vocab.get("<unk>").copied().unwrap_or(self.unk);
        let mut out = Vec::with_capacity(pieces.len() + 1);
        for p in &pieces {
            match self.vocab.get(p) {
                Some(&id) => out.push(id),
                None if self.src_sp.byte_fallback => {
                    out.extend(p.bytes().map(|b| self.vocab.get(&byte_piece(b)).copied().unwrap_or(unk_id)))
                }
                // SentencePiece fuses a run of unknown characters into one <unk>.
                None if out.last() == Some(&unk_id) => {}
                None => out.push(unk_id),
            }
        }
        out.push(self.eos);
        out
    }

    fn decode(&self, ids: &[i64]) -> String {
        join_pieces(
            ids.iter()
                .filter(|&&id| id != self.eos && id != self.unk && id != self.pad)
                .filter_map(|id| self.id_to_piece.get(id).map(String::as_str)),
        )
    }
}
