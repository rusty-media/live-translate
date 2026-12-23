//! Subword tokenizer interface shared by the Marian and T5 tokenizers.

pub trait SubwordTokenizer: Send + Sync {
    /// Encodes raw text into the full encoder input, including any task prefix (T5 `en: `) and the trailing eos.
    fn encode(&self, text: &str) -> Vec<i64>;
    /// Decodes ids back into text, skipping special/control tokens.
    fn decode(&self, ids: &[i64]) -> String;
}

/// NFKC, trim (chars <= ' ' like Kotlin's `trim()`), collapse ASCII whitespace runs (Java `\s+`), prefix one space,
/// then map spaces to U+2581.
pub(crate) fn normalize(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    let nfkc: String = text.nfkc().collect();
    let trimmed = nfkc.trim_matches(|c: char| c <= ' ');
    let mut out = String::with_capacity(trimmed.len() + 3);
    out.push('\u{2581}');
    let mut in_ws = false;
    for c in trimmed.chars() {
        if matches!(c, ' ' | '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r') {
            if !in_ws {
                out.push('\u{2581}');
                in_ws = true;
            }
        } else {
            in_ws = false;
            out.push(c);
        }
    }
    out
}
