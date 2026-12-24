use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SourceLang {
    En,
    Zh,
    Ja,
}

impl SourceLang {
    pub fn code(self) -> &'static str {
        match self {
            SourceLang::En => "EN",
            SourceLang::Zh => "ZH",
            SourceLang::Ja => "JA",
        }
    }
}

/// Which language the speech is in: detected per sentence (`Auto`) or fixed by the user. A fixed language
/// lets the app load only that language's model up front. Chinese is the default, as on Android.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SourceMode {
    Auto,
    En,
    #[default]
    Zh,
    Ja,
}

impl SourceMode {
    /// The fixed language, or `None` for `Auto`.
    pub fn fixed(self) -> Option<SourceLang> {
        match self {
            SourceMode::Auto => None,
            SourceMode::En => Some(SourceLang::En),
            SourceMode::Zh => Some(SourceLang::Zh),
            SourceMode::Ja => Some(SourceLang::Ja),
        }
    }
}

pub trait LanguageDetector: Send + Sync {
    fn detect(&self, text: &str) -> SourceLang;
}

/// Heuristic detector: any Hiragana (`\u{3040}..=\u{309F}`) or Katakana (`\u{30A0}..=\u{30FF}`) -> `Ja`, else >= 30%
/// CJK Unified Ideographs (`\u{4E00}..=\u{9FFF}`) -> `Zh`, else `En`. Japanese written only in Kanji reads as `Zh`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CjkRatioLanguageDetector;

impl LanguageDetector for CjkRatioLanguageDetector {
    fn detect(&self, text: &str) -> SourceLang {
        let mut non_ws = 0usize;
        let mut cjk = 0usize;
        for ch in text.chars() {
            if ('\u{3040}'..='\u{30FF}').contains(&ch) {
                return SourceLang::Ja;
            }
            if !ch.is_whitespace() {
                non_ws += 1;
                if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
                    cjk += 1;
                }
            }
        }
        if non_ws == 0 {
            return SourceLang::En;
        }
        if (cjk as f32 / non_ws as f32) >= 0.30 {
            SourceLang::Zh
        } else {
            SourceLang::En
        }
    }
}

#[derive(Debug, Error)]
pub enum TranslateError {
    #[error("model not loaded: {0}")]
    ModelNotLoaded(String),
    #[error("inference failed: {0}")]
    Inference(String),
}

pub trait Translator: Send + Sync {
    fn translate(
        &self,
        text: &str,
        source: SourceLang,
        target_lang: &str,
    ) -> Result<String, TranslateError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_english_when_below_cjk_threshold() {
        let det = CjkRatioLanguageDetector;
        assert_eq!(det.detect("Hello world, this is a test."), SourceLang::En);
        assert_eq!(det.detect(""), SourceLang::En);
    }

    #[test]
    fn detects_chinese_at_or_above_30_percent_cjk() {
        let det = CjkRatioLanguageDetector;
        assert_eq!(det.detect("你好世界"), SourceLang::Zh);
        assert_eq!(det.detect("你好ab"), SourceLang::Zh); // 2/4 = 50%
        assert_eq!(det.detect("你abcdef"), SourceLang::En); // 1/7 = 14%
    }

    #[test]
    fn detects_japanese_by_any_kana() {
        let det = CjkRatioLanguageDetector;
        assert_eq!(det.detect("おはようございます"), SourceLang::Ja); // Hiragana
        assert_eq!(det.detect("コンピューター"), SourceLang::Ja); // Katakana
        assert_eq!(det.detect("今日は天気がいいですね。"), SourceLang::Ja); // Kanji + Kana
        assert_eq!(det.detect("東京都知事選挙の結果"), SourceLang::Ja); // one Kana among Kanji
        assert_eq!(det.detect("OK, let's go to the カフェ"), SourceLang::Ja);
        // The edges of both blocks.
        for ch in ['\u{3040}', '\u{309F}', '\u{30A0}', '\u{30FF}'] {
            assert_eq!(det.detect(&ch.to_string()), SourceLang::Ja, "{ch:?}");
        }
        // Without Kana the CJK ratio decides, so Kanji-only text reads as Chinese.
        assert_eq!(det.detect("東京"), SourceLang::Zh);
        assert_eq!(det.detect("你好。"), SourceLang::Zh);
    }

    #[test]
    fn japanese_code_and_fixed_mode() {
        assert_eq!(SourceLang::Ja.code(), "JA");
        assert_eq!(SourceMode::Ja.fixed(), Some(SourceLang::Ja));
    }
}
