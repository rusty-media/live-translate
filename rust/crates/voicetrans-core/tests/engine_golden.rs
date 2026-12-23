//! Port of `NmtEngineGoldenTest.kt`: the real envit5 (EN) and HachimiMT (ZH) models through ONNX Runtime.
//!
//! The ORT tests are `#[ignore]`: run them with `VOICETRANS_ORT_LIB=… VOICETRANS_MODELS_DIR=… cargo test -p
//! voicetrans-core --test engine_golden -- --ignored`. int8 kernels round differently on each runtime build and CPU,
//! so translations are compared with the Python references by chrF, not exact text.

mod common;

use std::sync::{Mutex, MutexGuard, OnceLock};

use serde::Deserialize;
use voicetrans_core::chrf::sentence_chrf;
use voicetrans_core::nmt::engine::{load_engine, TextEngine, TextEngineImpl, TranslateMode};
use voicetrans_core::nmt::{EN_MODEL_DIR, ZH_MODEL_DIR};
use voicetrans_core::runtime;

const LINE_CHRF_FLOOR: f64 = 40.0;
const MEAN_CHRF_FLOOR: f64 = 80.0;

#[derive(Deserialize)]
struct SuiteItem {
    id: String,
    lang: String,
    text: String,
    #[serde(rename = "final")]
    final_: String,
}

struct Engines {
    en: TextEngineImpl,
    zh: TextEngineImpl,
}

impl Engines {
    fn for_lang(&mut self, lang: &str) -> &mut TextEngineImpl {
        if lang == "EN" {
            &mut self.en
        } else {
            &mut self.zh
        }
    }
}

/// One shared pair of engines: the tests take turns instead of loading the models once each.
fn engines() -> MutexGuard<'static, Engines> {
    static ENGINES: OnceLock<Mutex<Engines>> = OnceLock::new();
    ENGINES
        .get_or_init(|| {
            let lib = common::ort_lib().expect("set VOICETRANS_ORT_LIB to libonnxruntime");
            let env = runtime::init(&lib).expect("ORT init");
            let models = common::models_dir();
            let en = load_engine(&env, &models.join(EN_MODEL_DIR)).expect("load EN model");
            let zh = load_engine(&env, &models.join(ZH_MODEL_DIR)).expect("load ZH model");
            Mutex::new(Engines { en, zh })
        })
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

fn suite() -> Vec<SuiteItem> {
    let p = common::repo_root().join("app/src/androidTest/assets/nmt/translations.json");
    serde_json::from_slice(&std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
        .expect("suite json")
}

fn suite_lines() -> Vec<SuiteItem> {
    let lines: Vec<SuiteItem> = suite()
        .into_iter()
        .filter(|i| {
            let (prefix, digits) = i.id.split_at(2.min(i.id.len()));
            (prefix == "en" || prefix == "zh")
                && !digits.is_empty()
                && digits.chars().all(|c| c.is_ascii_digit())
        })
        .collect();
    assert_eq!(lines.len(), 20, "expected 20 suite lines");
    lines
}

fn has_cjk(s: &str) -> bool {
    s.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

#[test]
#[ignore = "needs VOICETRANS_ORT_LIB and the NMT models"]
fn finals_close_to_reference() {
    let mut eng = engines();
    let mut exact = 0;
    let mut scores = Vec::new();
    for item in suite_lines() {
        let actual = eng
            .for_lang(&item.lang)
            .translate(&item.text, TranslateMode::Final)
            .expect("translate");
        if actual == item.final_ {
            exact += 1;
        } else {
            eprintln!(
                "GOLDEN-DIFF {} expected: '{}' actual: '{}'",
                item.id, item.final_, actual
            );
        }
        let score = sentence_chrf(&actual, &item.final_);
        eprintln!("{} chrF {score:.1}", item.id);
        assert!(
            score >= LINE_CHRF_FLOOR,
            "{}: chrF {score} < {LINE_CHRF_FLOOR} for '{actual}' (reference '{}')",
            item.id,
            item.final_
        );
        scores.push(score);
    }
    let mean = scores.iter().sum::<f64>() / scores.len() as f64;
    let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
    eprintln!(
        "Finals: {exact} / {} identical to the reference, mean chrF {mean:.1}, min {min:.1}",
        scores.len()
    );
    assert!(
        mean >= MEAN_CHRF_FLOOR,
        "mean chrF {mean} < {MEAN_CHRF_FLOOR}"
    );
}

#[test]
#[ignore = "needs VOICETRANS_ORT_LIB and the NMT models"]
fn drafts_non_empty_no_cjk() {
    let mut eng = engines();
    for item in suite_lines() {
        let actual = eng
            .for_lang(&item.lang)
            .translate(&item.text, TranslateMode::Draft)
            .expect("translate");
        assert!(
            !actual.trim().is_empty(),
            "draft for {} must be non-empty",
            item.id
        );
        assert!(
            !has_cjk(&actual),
            "draft for {} must not contain CJK: '{actual}'",
            item.id
        );
    }
}

#[test]
#[ignore = "needs VOICETRANS_ORT_LIB and the NMT models"]
fn long_line_ends_with_eos() {
    let item = suite()
        .into_iter()
        .find(|i| i.id == "rf02_long_en")
        .expect("rf02_long_en");
    let mut eng = engines();
    let en = &mut eng.en;
    let input = en.tokenizer().encode(&item.text);
    let eos = en.engine().meta().eos;
    let out = en
        .engine_mut()
        .generate(&input, 4, 128)
        .expect("generate");
    assert!(
        out.len() < 128,
        "generated {} tokens, must be below 128",
        out.len()
    );
    assert_eq!(
        out.last().copied(),
        Some(eos),
        "must end with eos {eos}: {out:?}"
    );
}

#[test]
#[ignore = "needs VOICETRANS_ORT_LIB and the NMT models"]
fn edge_lines_translate() {
    let mut eng = engines();
    assert_eq!(
        eng.en
            .translate("", TranslateMode::Final)
            .expect("empty EN"),
        ""
    );
    assert_eq!(
        eng.zh
            .translate("", TranslateMode::Final)
            .expect("empty ZH"),
        ""
    );
    assert_eq!(
        eng.en
            .translate("  \n ", TranslateMode::Draft)
            .expect("blank EN"),
        ""
    );
    for (lang, text) in [
        ("EN", "😀 lol"),
        ("EN", "１２３"),
        ("ZH", "我们明天开meeting"),
    ] {
        for mode in [TranslateMode::Final, TranslateMode::Draft] {
            let actual = eng.for_lang(lang).translate(text, mode).expect("translate");
            eprintln!("{text:?} ({mode:?}) -> {actual:?}");
            assert!(
                !actual.trim().is_empty(),
                "{text:?} ({mode:?}) must translate to non-empty text"
            );
            assert!(
                !has_cjk(&actual),
                "{text:?} ({mode:?}) must have no CJK: '{actual}'"
            );
        }
    }
}

/// Reference values from sacrebleu 2.x `sentence_chrf(hyp, [ref]).score` (chrF, word_order 0), rounded to one decimal.
#[test]
fn chrf_matches_sacrebleu() {
    let cases = [
        ("Hôm nay trời đẹp quá.", "Thời tiết hôm nay rất đẹp.", 23.4),
        (
            "Chúng ta sẽ họp vào ngày mai.",
            "Ngày mai chúng ta có cuộc họp.",
            36.8,
        ),
        ("The cat sat on the mat.", "The cat is on the mat.", 67.2),
        (
            "Tôi thích ăn phở bò.",
            "Tôi rất thích ăn phở bò Hà Nội.",
            52.7,
        ),
        ("hello", "xin chào thế giới", 3.3),
        ("ok", "okay", 47.2),
    ];
    for (hyp, reference, expected) in cases {
        let got = sentence_chrf(hyp, reference);
        assert_eq!(
            format!("{got:.1}"),
            format!("{expected:.1}"),
            "chrF({hyp:?}, {reference:?}) = {got}"
        );
    }
    assert_eq!(sentence_chrf("", ""), 100.0);
    assert_eq!(sentence_chrf("abc", ""), 0.0);
    assert_eq!(sentence_chrf("same text", "same text"), 100.0);
}
