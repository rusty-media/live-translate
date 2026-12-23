//! Translates a file line by line (FINAL mode) for a FLORES chrF++ comparison with the Python reference.
//!
//! `cargo run --release -p voicetrans-core --example flores_eval -- <models_dir> <ort_lib> <input.txt> <en|zh> <out.txt>`
//! then score `out.txt` with sacrebleu (`corpus_chrf(hyp, [ref], word_order=2)`).

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use voicetrans_core::nmt::{load_engine, TextEngine, TranslateMode, EN_MODEL_DIR, ZH_MODEL_DIR};
use voicetrans_core::runtime;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("flores_eval: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [models, ort_lib, input, lang, out] = args.as_slice() else {
        return Err(
            "usage: flores_eval <models_dir> <ort_lib> <input.txt> <en|zh> <out.txt>".into(),
        );
    };
    let models = PathBuf::from(models);
    let env = runtime::init(&PathBuf::from(ort_lib))?;
    let mut engine = match lang.as_str() {
        "en" => load_engine(&env, &models.join(EN_MODEL_DIR))?,
        "zh" => load_engine(&env, &models.join(ZH_MODEL_DIR))?,
        other => return Err(format!("unknown language {other:?} (en or zh)").into()),
    };
    let text = std::fs::read_to_string(input)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let start = Instant::now();
    let mut count = 0u32;
    for line in text.lines() {
        let vi = engine.translate(line, TranslateMode::Final)?;
        writeln!(file, "{vi}")?;
        count += 1;
    }
    file.flush()?;
    let elapsed = start.elapsed();
    eprintln!(
        "{count} lines in {:.1} s ({:.0} ms per sentence)",
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() * 1000.0 / f64::from(count.max(1))
    );
    Ok(())
}
