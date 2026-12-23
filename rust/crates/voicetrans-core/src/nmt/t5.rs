//! T5 tokenizer for VietAI envit5-translation: SentencePiece (`spiece.model`, BPE for envit5, unigram for stock
//! T5), model id = piece index.
//!
//! The model translates in both directions and is told which by a text prefix: the input is `en: <text>` and the
//! output starts with `vi: `, which [`T5Tokenizer::decode`] strips.

use crate::error::CoreError;

use super::meta::NmtMeta;
use super::spm::{byte_piece, join_pieces, SentencePieceModel};
use super::tokenizer::{normalize, SubwordTokenizer};

const SOURCE_PREFIX: &str = "en: ";
const TARGET_PREFIX: &str = "vi:";

pub struct T5Tokenizer {
    sp: SentencePieceModel,
    eos: i64,
    unk: i64,
    pad: i64,
}

impl T5Tokenizer {
    pub fn new(spiece: &[u8], meta: &NmtMeta) -> Result<Self, CoreError> {
        Ok(T5Tokenizer { sp: SentencePieceModel::load(spiece)?, eos: meta.eos, unk: meta.unk, pad: meta.pad })
    }
}

impl SubwordTokenizer for T5Tokenizer {
    fn encode(&self, text: &str) -> Vec<i64> {
        if text.chars().all(char::is_whitespace) {
            return vec![self.eos];
        }
        let normalized = normalize(&format!("{SOURCE_PREFIX}{}", text.trim()));
        let id_of = |p: &str| self.sp.piece_to_index.get(p).map(|&i| i as i64);
        let mut out = Vec::new();
        for p in self.sp.pieces_of(&normalized) {
            match id_of(&p) {
                Some(id) => out.push(id),
                None if self.sp.byte_fallback => {
                    out.extend(p.bytes().map(|b| id_of(&byte_piece(b)).unwrap_or(self.unk)))
                }
                // SentencePiece fuses a run of unknown characters into one <unk>.
                None if out.last() == Some(&self.unk) => {}
                None => out.push(self.unk),
            }
        }
        out.push(self.eos);
        out
    }

    fn decode(&self, ids: &[i64]) -> String {
        // Sentinel tokens (<extra_id_n>) live past the SentencePiece vocabulary and are skipped.
        let text = join_pieces(
            ids.iter()
                .filter(|&&id| id != self.eos && id != self.unk && id != self.pad && id >= 0)
                .filter_map(|&id| self.sp.pieces.get(id as usize).map(String::as_str)),
        );
        text.strip_prefix(TARGET_PREFIX).unwrap_or(&text).trim_matches(|c: char| c <= ' ').to_string()
    }
}
