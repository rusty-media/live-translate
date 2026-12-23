//! Rewrites ONNX models with ONNX Runtime's EXTENDED graph optimizations applied, so the apps skip that work at
//! every load (OPUS zh-vi: about 520 → 195 ms on an M1, same output, same speed).
//!
//! Run it with the ONNX Runtime the apps ship (sherpa-onnx v2.0.1 bundles 1.28.2): an optimized file can contain
//! fused ops that only that runtime version knows. CPU provider only, so nothing hardware-specific is baked in
//! (EXTENDED, not ALL: layout transforms of the ALL level are CPU-model specific).
//!
//! Usage: `ort_preopt <ort_lib> <in.onnx> <out.onnx> [<in.onnx> <out.onnx> ...]`
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 || (args.len() - 1) % 2 != 0 {
        eprintln!("usage: ort_preopt <ort_lib> <in.onnx> <out.onnx> [...]");
        std::process::exit(2);
    }
    let env = voicetrans_core::runtime::init(Path::new(&args[0])).expect("ONNX Runtime");
    for pair in args[1..].chunks(2) {
        let (src, dst) = (Path::new(&pair[0]), Path::new(&pair[1]));
        let t = std::time::Instant::now();
        Session::builder(&env)
            .expect("builder")
            .with_optimization_level(GraphOptimizationLevel::Level2)
            .expect("level")
            .with_optimized_model_path(dst)
            .expect("optimized path")
            .commit_from_file(src)
            .unwrap_or_else(|e| panic!("{}: {e}", src.display()));
        eprintln!("{} -> {} in {:?}", src.display(), dst.display(), t.elapsed());
    }
}
