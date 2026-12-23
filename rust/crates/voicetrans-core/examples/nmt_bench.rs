//! Measures engine load time and per-sentence latency (FINAL and DRAFT) on a suite of lines, and prints the
//! translations (`id`, FINAL, DRAFT) so two builds can be compared for speed and for identical output.
//!
//! `cargo run --release -p voicetrans-core --example nmt_bench -- <model_dir> <ort_lib> <suite.json> <en|zh> [loads] [passes]` (`<model_dir>`: one model folder, e.g. `build/models/nmt/envit5`)
//! `suite.json` holds `{"en": [{"id", "src", "ref"}], "zh": [...]}`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use voicetrans_core::nmt::{load_engine, TextEngine, TextEngineImpl, TranslateMode};
use voicetrans_core::runtime;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nmt_bench: {e}");
            ExitCode::FAILURE
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i]
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (models, ort_lib, suite, lang, loads, passes) = match args.as_slice() {
        [m, o, s, l] => (m, o, s, l, 3usize, 1usize),
        [m, o, s, l, n] => (m, o, s, l, n.parse()?, 1),
        [m, o, s, l, n, p] => (m, o, s, l, n.parse()?, p.parse::<usize>()?.max(1)),
        _ => return Err("usage: nmt_bench <model_dir> <ort_lib> <suite.json> <en|zh> [loads] [passes]".into()),
    };
    // One model folder (e.g. build/models/nmt/envit5); its family is recognised from its tokenizer file.
    let model_dir = PathBuf::from(models);
    let env = runtime::init(&PathBuf::from(ort_lib))?;
    let load = || -> Result<TextEngineImpl, Box<dyn std::error::Error>> {
        Ok(load_engine(&env, &model_dir)?)
    };
    let mut load_ms = Vec::new();
    let mut engine = None;
    for _ in 0..loads.max(1) {
        drop(engine.take());
        let t = Instant::now();
        engine = Some(load()?);
        load_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let mut engine = engine.expect("loaded");
    load_ms.sort_by(f64::total_cmp);

    let suite: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(suite)?)?;
    let lines: Vec<(String, String)> = suite[lang.as_str()]
        .as_array()
        .ok_or("suite has no lines for this language")?
        .iter()
        .map(|l| (l["id"].as_str().unwrap_or("").to_string(), l["src"].as_str().unwrap_or("").to_string()))
        .collect();

    // Warm-up, as the app's first sentence also pays for it.
    let t = Instant::now();
    engine.translate(&lines[0].1, TranslateMode::Final)?;
    let first_ms = t.elapsed().as_secs_f64() * 1000.0;

    // Each line keeps its fastest pass: other load on the machine only ever makes a pass slower.
    let mut finals = vec![f64::INFINITY; lines.len()];
    let mut drafts = vec![f64::INFINITY; lines.len()];
    for pass in 0..passes {
        for (i, (id, src)) in lines.iter().enumerate() {
            let t = Instant::now();
            let final_ = engine.translate(src, TranslateMode::Final)?;
            finals[i] = finals[i].min(t.elapsed().as_secs_f64() * 1000.0);
            let t = Instant::now();
            let draft = engine.translate(src, TranslateMode::Draft)?;
            drafts[i] = drafts[i].min(t.elapsed().as_secs_f64() * 1000.0);
            if pass == 0 {
                println!("{id}\t{final_}\t{draft}");
            }
        }
    }
    let (final_total, draft_total) = (finals.iter().sum::<f64>(), drafts.iter().sum::<f64>());
    finals.sort_by(f64::total_cmp);
    drafts.sort_by(f64::total_cmp);
    eprintln!(
        "lang={lang} load_ms median={:.0} min={:.0} first_sentence_ms={:.0} final p50={:.0} p95={:.0} draft p50={:.0} p95={:.0} total final={:.0} draft={:.0} n={}",
        percentile(&load_ms, 0.5),
        load_ms[0],
        first_ms,
        percentile(&finals, 0.5),
        percentile(&finals, 0.95),
        percentile(&drafts, 0.5),
        percentile(&drafts, 0.95),
        final_total,
        draft_total,
        lines.len()
    );
    Ok(())
}
