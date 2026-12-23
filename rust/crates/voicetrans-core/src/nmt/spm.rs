//! Minimal reader for SentencePiece `.model` files (protobuf `ModelProto`).
//!
//! Only field 1 (repeated `SentencePiece`: 1 = piece string, 2 = float score) and the trainer spec's model type
//! (field 2, sub-field 3: 1 = unigram, 2 = BPE; sub-field 35: byte fallback) are read; everything else is skipped by wire type.

use std::collections::HashMap;

use crate::error::CoreError;

#[derive(Debug, Clone)]
pub struct SentencePieceModel {
    pub pieces: Vec<String>,
    pub scores: Vec<f32>,
    pub piece_to_index: HashMap<String, usize>,
    /// True for a BPE model (scores rank merges), false for unigram (scores are log-probabilities).
    pub is_bpe: bool,
    /// Text no piece covers is spelled as UTF-8 byte pieces (`<0xF0>` ...) instead of `<unk>`.
    pub byte_fallback: bool,
}

/// The byte piece SentencePiece uses for `b` with byte fallback, e.g. `<0xF0>`.
pub fn byte_piece(b: u8) -> String {
    format!("<0x{b:02X}>")
}

/// Joins decoded pieces into text: byte pieces (`<0xF0>` ...) are reassembled into UTF-8, `▁` becomes a space, and
/// the result is trimmed.
pub fn join_pieces<'a>(pieces: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::new();
    let mut bytes: Vec<u8> = Vec::new();
    for p in pieces {
        let byte = p
            .strip_prefix("<0x")
            .and_then(|h| h.strip_suffix('>'))
            .filter(|h| h.len() == 2)
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match byte {
            Some(b) => bytes.push(b),
            None => {
                if !bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                out.push_str(p);
            }
        }
    }
    if !bytes.is_empty() {
        out.push_str(&String::from_utf8_lossy(&bytes));
    }
    out.replace('\u{2581}', " ").trim_matches(|c: char| c <= ' ').to_string()
}

fn bad(msg: &str) -> CoreError {
    CoreError::ModelFiles(format!("sentencepiece model: {msg}"))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn varint(&mut self) -> Result<u64, CoreError> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = *self.buf.get(self.pos).ok_or_else(|| bad("truncated varint"))?;
            self.pos += 1;
            if shift < 64 {
                result |= u64::from(b & 0x7F) << shift;
            }
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], CoreError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or_else(|| bad("truncated field"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, wire: u64) -> Result<(), CoreError> {
        match wire {
            0 => {
                self.varint()?;
            }
            1 => {
                self.take(8)?;
            }
            2 => {
                let n = self.varint()? as usize;
                self.take(n)?;
            }
            5 => {
                self.take(4)?;
            }
            w => return Err(bad(&format!("unsupported wire type {w}"))),
        }
        Ok(())
    }
}

impl SentencePieceModel {
    pub fn load(bytes: &[u8]) -> Result<Self, CoreError> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let mut pieces = Vec::new();
        let mut scores = Vec::new();
        let mut is_bpe = false;
        let mut byte_fallback = false;
        while r.pos < bytes.len() {
            let tag = r.varint()?;
            if tag >> 3 == 1 && tag & 7 == 2 {
                let len = r.varint()? as usize;
                let mut sub = Reader { buf: r.take(len)?, pos: 0 };
                let mut piece = String::new();
                let mut score = 0.0f32;
                while sub.pos < sub.buf.len() {
                    let t = sub.varint()?;
                    match (t >> 3, t & 7) {
                        (1, 2) => {
                            let n = sub.varint()? as usize;
                            piece = String::from_utf8_lossy(sub.take(n)?).into_owned();
                        }
                        (2, 5) => {
                            let b = sub.take(4)?;
                            score = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        }
                        (_, w) => sub.skip(w)?,
                    }
                }
                pieces.push(piece);
                scores.push(score);
            } else if tag >> 3 == 2 && tag & 7 == 2 {
                let len = r.varint()? as usize;
                let mut sub = Reader { buf: r.take(len)?, pos: 0 };
                while sub.pos < sub.buf.len() {
                    let t = sub.varint()?;
                    match (t >> 3, t & 7) {
                        (3, 0) => is_bpe = sub.varint()? == 2,
                        (35, 0) => byte_fallback = sub.varint()? != 0,
                        (_, w) => sub.skip(w)?,
                    }
                }
            } else {
                r.skip(tag & 7)?;
            }
        }
        let piece_to_index = pieces.iter().enumerate().map(|(i, p)| (p.clone(), i)).collect();
        Ok(Self { pieces, scores, piece_to_index, is_bpe, byte_fallback })
    }
}

/// Longest piece tried by [`SentencePieceModel::unigram_pieces`], in chars.
const MAX_PIECE_CHARS: usize = 32;

impl SentencePieceModel {
    /// Segments already-normalized text with the model's own algorithm (BPE or unigram).
    pub fn pieces_of(&self, normalized: &str) -> Vec<String> {
        if self.is_bpe {
            self.bpe_pieces(normalized)
        } else {
            self.unigram_pieces(normalized)
        }
    }

    /// BPE: starting from single characters, repeatedly merges the adjacent pair whose merged piece scores highest
    /// (the leftmost of equals). A merge changes only the two pairs next to it, so only those are looked up again.
    pub fn bpe_pieces(&self, normalized: &str) -> Vec<String> {
        // Symbol `i` is `normalized[bounds[i]..bounds[i + 1]]`; `pairs[i]` scores merging symbols `i` and `i + 1`.
        let mut bounds = char_bounds(normalized);
        let pair_score = |bounds: &[usize], i: usize| -> f32 {
            self.piece_to_index
                .get(&normalized[bounds[i]..bounds[i + 2]])
                .map_or(f32::NEG_INFINITY, |&idx| self.scores[idx])
        };
        let mut pairs: Vec<f32> =
            (0..bounds.len().saturating_sub(2)).map(|i| pair_score(&bounds, i)).collect();
        loop {
            let mut best = (0, f32::NEG_INFINITY);
            for (i, &score) in pairs.iter().enumerate() {
                if score > best.1 {
                    best = (i, score);
                }
            }
            let (i, score) = best;
            if score == f32::NEG_INFINITY {
                break;
            }
            bounds.remove(i + 1);
            pairs.remove(i);
            if i < pairs.len() {
                pairs[i] = pair_score(&bounds, i);
            }
            if i > 0 {
                pairs[i - 1] = pair_score(&bounds, i - 1);
            }
        }
        bounds.windows(2).map(|w| normalized[w[0]..w[1]].to_string()).collect()
    }

    /// Viterbi segmentation of already-normalized text (see `tokenizer::normalize`) into the unigram model's pieces
    /// (highest total score). A character no piece covers becomes a one-char piece the caller maps to `unk`.
    pub fn unigram_pieces(&self, normalized: &str) -> Vec<String> {
        let bounds = char_bounds(normalized);
        let n = bounds.len() - 1;
        let mut dp = vec![f32::NEG_INFINITY; n + 1];
        let mut best_prev = vec![usize::MAX; n + 1];
        dp[0] = 0.0;

        for i in 0..n {
            if dp[i] == f32::NEG_INFINITY {
                continue;
            }
            for end in (i + 1)..=n.min(i + MAX_PIECE_CHARS) {
                if let Some(&idx) = self.piece_to_index.get(&normalized[bounds[i]..bounds[end]]) {
                    let score = dp[i] + self.scores[idx];
                    if score > dp[end] {
                        dp[end] = score;
                        best_prev[end] = i;
                    }
                }
            }
            // Fallback for a single character not in the piece vocabulary.
            if dp[i + 1] == f32::NEG_INFINITY {
                dp[i + 1] = dp[i] - 10000.0;
                best_prev[i + 1] = i;
            }
        }

        let mut pieces = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let prev = best_prev[cur];
            pieces.push(normalized[bounds[prev]..bounds[cur]].to_string());
            cur = prev;
        }
        pieces.reverse();
        pieces
    }
}

/// Byte offset of every char of `s`, then `s.len()`.
fn char_bounds(s: &str) -> Vec<usize> {
    s.char_indices().map(|(i, _)| i).chain([s.len()]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(pieces: &[(&str, f32)], is_bpe: bool) -> SentencePieceModel {
        SentencePieceModel {
            pieces: pieces.iter().map(|p| p.0.to_string()).collect(),
            scores: pieces.iter().map(|p| p.1).collect(),
            piece_to_index: pieces.iter().enumerate().map(|(i, p)| (p.0.to_string(), i)).collect(),
            is_bpe,
            byte_fallback: false,
        }
    }

    /// The textbook algorithm: looks every pair up again after every merge.
    fn naive_bpe(m: &SentencePieceModel, text: &str) -> Vec<String> {
        let mut symbols: Vec<String> = text.chars().map(String::from).collect();
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&idx) = m.piece_to_index.get(&format!("{}{}", symbols[i], symbols[i + 1])) {
                    if best.is_none_or(|b| m.scores[idx] > b.1) {
                        best = Some((i, m.scores[idx]));
                    }
                }
            }
            let Some((i, _)) = best else { return symbols };
            let right = symbols.remove(i + 1);
            symbols[i].push_str(&right);
        }
    }

    #[test]
    fn bpe_matches_the_naive_algorithm() {
        // Multi-byte chars, equal scores and pieces reachable in several ways.
        let m = model(
            &[
                ("aa", -1.0), ("ab", -1.0), ("ba", -2.0), ("aab", -0.5), ("ại", -1.5), ("aại", -0.2),
                ("bb", -3.0), ("abab", -2.5), ("ab大", -1.0), ("大大", -0.1), ("b大", -4.0),
            ],
            true,
        );
        let alphabet = ['a', 'b', 'ạ', 'i', '大', '😀'];
        let mut seed = 7u32;
        for len in 0..60 {
            for _ in 0..20 {
                let text: String = (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        alphabet[(seed >> 16) as usize % alphabet.len()]
                    })
                    .collect();
                assert_eq!(m.bpe_pieces(&text), naive_bpe(&m, &text), "{text}");
            }
        }
    }

    #[test]
    fn unigram_takes_the_best_total_and_keeps_unknown_chars() {
        let m = model(&[("a", -3.0), ("大", -3.0), ("a大", -4.0), ("大人", -1.0)], false);
        assert_eq!(m.unigram_pieces("a大"), ["a大"]);
        assert_eq!(m.unigram_pieces("a大人"), ["a", "大人"]);
        assert_eq!(m.unigram_pieces("a😀大"), ["a", "😀", "大"]);
        assert!(m.unigram_pieces("").is_empty());
    }
}
