mod common;

use voicetrans_core::nmt::{NmtMeta, SentencePieceModel};

#[test]
fn meta_defaults_match_kotlin() {
    let m = NmtMeta::parse(r#"{"model":"x"}"#).unwrap();
    assert_eq!(m.model, "x");
    assert_eq!((m.eos, m.pad, m.unk, m.decoder_start), (0, 1, 3, 2));
    assert_eq!(m.forced_bos, None);
    assert_eq!(m.src_lang_token, None);
    assert!(m.bad_words.is_empty());
    assert!(!m.forced_eos_at_max);
    assert_eq!(m.length_penalty, 1.0);
    assert!(m.early_stopping);
    assert_eq!((m.num_layers, m.num_heads, m.head_dim), (6, 8, 64));
    assert!(m.past_input_names.is_empty());
}

#[test]
fn meta_rejects_missing_model() {
    assert!(NmtMeta::parse("{}").is_err());
}

#[test]
fn meta_parses_published_envit5() {
    let bytes = common::read_model("nmt/envit5/meta.json");
    let m = NmtMeta::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
    assert_eq!(m.model, "envit5-translation");
    assert_eq!(m.eos, 1);
    assert_eq!(m.past_input_names.len(), 4 * m.num_layers);
}

#[test]
fn spm_loads_envit5_as_bpe() {
    let spm = SentencePieceModel::load(&common::read_model("nmt/envit5/spiece.model")).unwrap();
    assert_eq!(spm.pieces.len(), 50_000);
    assert_eq!(spm.pieces.len(), spm.scores.len());
    assert!(spm.is_bpe);
}

#[test]
fn spm_loads_hachimi_source_as_bpe() {
    let spm = SentencePieceModel::load(&common::read_model("nmt/hachimi-zh-vi/source.spm")).unwrap();
    assert!(spm.pieces.len() > 10_000, "{}", spm.pieces.len());
    assert!(spm.is_bpe);
}
