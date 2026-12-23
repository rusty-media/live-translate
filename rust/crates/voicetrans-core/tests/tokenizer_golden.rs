mod common;

use serde::Deserialize;
use voicetrans_core::nmt::marian::MarianTokenizer;
use voicetrans_core::nmt::t5::T5Tokenizer;
use voicetrans_core::nmt::tokenizer::SubwordTokenizer;
use voicetrans_core::nmt::NmtMeta;

#[derive(Deserialize)]
struct Entry {
    text: String,
    ids: Vec<i64>,
}

#[derive(Deserialize)]
struct GoldenSet {
    encode: Vec<Entry>,
    decode: Vec<Entry>,
}

fn goldens(model: &str) -> GoldenSet {
    let p = common::repo_root().join(format!("app/src/test/resources/nmt/tokenizer-{model}.json"));
    serde_json::from_slice(&std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
        .expect("golden json")
}

fn read_text(rel: &str) -> String {
    String::from_utf8(common::read_model(rel)).expect("utf8")
}

fn t5() -> T5Tokenizer {
    T5Tokenizer::new(
        &common::read_model("nmt/envit5/spiece.model"),
        &NmtMeta::parse(&read_text("nmt/envit5/meta.json")).unwrap(),
    )
    .unwrap()
}

fn marian() -> MarianTokenizer {
    MarianTokenizer::new(
        &common::read_model("nmt/hachimi-zh-vi/source.spm"),
        &common::read_model("nmt/hachimi-zh-vi/target.spm"),
        &read_text("nmt/hachimi-zh-vi/vocab.json"),
        &NmtMeta::parse(&read_text("nmt/hachimi-zh-vi/meta.json")).unwrap(),
    )
    .unwrap()
}

fn check_encode(t: &dyn SubwordTokenizer, set: &GoldenSet) {
    assert!(!set.encode.is_empty());
    for e in &set.encode {
        assert_eq!(t.encode(&e.text), e.ids, "encode {:?}", e.text);
    }
}

fn check_decode(t: &dyn SubwordTokenizer, set: &GoldenSet) {
    assert!(!set.decode.is_empty());
    for e in &set.decode {
        assert_eq!(t.decode(&e.ids), e.text, "decode ids {:?}", e.ids);
    }
}

#[test]
fn t5_encode_matches_hf() {
    check_encode(&t5(), &goldens("envit5"));
}

#[test]
fn t5_decode_matches_hf() {
    check_decode(&t5(), &goldens("envit5"));
}

#[test]
fn marian_encode_matches_hf() {
    check_encode(&marian(), &goldens("hachimi-zh-vi"));
}

#[test]
fn marian_decode_matches_hf() {
    check_decode(&marian(), &goldens("hachimi-zh-vi"));
}

#[test]
fn t5_adds_the_en_prefix_and_strips_the_vi_prefix() {
    let t = t5();
    // encode() prefixes "en: " (the "en" and ":" pieces); decode() keeps text that does not start with "vi:".
    let ids = t.encode("Hello");
    assert_eq!(t.decode(&ids), "en: Hello");
    // Model output starts with "vi:", which decode() removes.
    let out = t.encode("vi: Xin chào");
    assert_eq!(t.decode(&out[2..]), "Xin chào");
}

#[test]
fn t5_fuses_unknown_characters_into_one_unk() {
    let tok = t5();
    // Reference: HF tokenizer.json gives ... '▁the', '▁', '<unk>', '▁now', '</s>'
    assert_eq!(
        tok.encode("let's go to the 公司 now"),
        vec![1055, 49804, 2473, 49820, 49775, 841, 84, 50, 49765, 2, 1456, 1]
    );
}
