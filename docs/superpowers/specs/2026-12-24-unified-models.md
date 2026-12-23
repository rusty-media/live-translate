# One model set for Android and desktop (2026-12-24)

The user asked to unify the core and the models on every platform on the lightest set that loads fastest, translates
fastest and gives the best quality. This records what was measured and what was chosen. The raw numbers, outputs and
scripts are in `build/bench/` (not committed).

## Decision

| Stage | Before | After |
|---|---|---|
| ASR | streaming Zipformer bilingual zh-en 2023-02-20, int8 (199 MB) | **SenseVoice Small 2024-07-17 int8** (sherpa-onnx offline recognizer, 240 MB) behind Silero VAD and the Rust core's segmenter |
| EN→VI | NLLB-600M, vocabulary trimmed, int8 (481 MB, CC-BY-NC) | **VietAI envit5-translation** (T5 base) int8 (~316 MB, OpenRAIL) |
| ZH→VI | OPUS-MT zh-vi int8 (146 MB) | **HachimiMT-60 zh-vi** (Marian, 8+2 layers) int8 (~82 MB, CC-BY-4.0) |
| Load time | every load runs ORT's graph optimizer | the published ONNX files are **pre-optimized** (EXTENDED level) with ORT 1.28.2, the runtime both apps ship |

Total download: about 830 MB before, about 640 MB after (VAD and audio tagging unchanged).

The same code runs on both platforms: the Rust core (`voicetrans-core`) holds the segmenter, both tokenizers and the
seq2seq engine; Android reaches the segmenter and the translator through UniFFI, the desktop calls them directly. Both
call sherpa-onnx's offline recognizer for SenseVoice (Kotlin API on Android, C API on the desktop).

## Measurements

M1 Pro, 2 threads, int8, ONNX Runtime 1.28.2 (from sherpa-onnx v2.0.1) unless noted. "Suite" is 30 English and 30
Chinese spoken-video lines with hand-written Vietnamese references (`build/bench/suite.json`); FLORES is
FLORES-200 devtest, first 200 lines. chrF++ throughout.

### ASR (sherpa-onnx 2.0.4 Python, TTS audio of the suite, clean and with music at 10 dB)

| Model | Size | EN WER clean / music | ZH CER clean / music | Real-time factor | Text |
|---|---|---|---|---|---|
| Zipformer bilingual (before) | 199 MB | 21.4 / 15.4 % | 1.4 / 2.0 % | 0.075 | ALL CAPS, no punctuation |
| **SenseVoice int8** | 240 MB | **0.9 / 1.7 %** | 1.4 / **1.2 %** | **0.036** | cased, punctuated |
| zipformer-small bilingual | 50 MB | 28.1 / 28.1 % | 56.5 / 63.7 % | 0.041 | broken |
| paraformer-zh-small | 82 MB | 7.0 / 12.8 % | 1.7 / 1.7 % | 0.015 | lowercase |
| zipformer zh-en 2023-11-22 (offline) | 76 MB | 4.3 / 6.4 % | 6.3 / 7.2 % | 0.019 | ALL CAPS |

SenseVoice decodes a 2 / 5 / 10 s segment in 0.08 / 0.16 / 0.32 s on the M1. Partials are re-decodes of the
newest ≤ 6 s every 1 s (about 15 % of one core on the M1, so roughly 30–45 % on a phone; do not go below 1 s).
Through the desktop C API: "Good morning, everyone." in 78 ms, "大家早上好。" in 64 ms.

### Translation

| Model | Suite chrF++ (Rust core) | FLORES chrF++ (fp32, Python) | Load (raw → pre-optimized) | Final p50 / p95 | Draft p50 |
|---|---|---|---|---|---|
| NLLB-600M (before) | 59.6 | 57.4 | 1262 → 814 ms | 219 / 327 ms | 148 ms |
| **envit5** | **65.5** | **60.9** | 1126 → **505 ms** | **161–195 / 249–282 ms** | **99–111 ms** |
| OPUS-MT zh-vi (before) | 43.1 | 29.8 | 478 → 239 ms | 75 / 116 ms | 32 ms |
| **HachimiMT zh-vi** | **75.1** | **40.3** | 266 → **131 ms** | **27–34 / 43–50 ms** | **15–19 ms** |

Latency ranges are separate runs on a laptop that was busy with other work; the int8 files that ship score
60.7 (envit5) and 40.2 (Hachimi) chrF++ on FLORES with the Python reference tokenizer.

Pre-optimizing changes nothing in the output (identical translations on the suite) or in per-sentence speed; it
only removes the optimizer pass from every load.

Rejected for EN: opus-mt-en-vi (FLORES 44.9), NLLB (bigger, slower, worse, non-commercial licence). Rejected for
ZH: OPUS-MT zh-vi (much worse on dialogue), hirashiba-mt (not better than Hachimi), NLLB for Chinese (much bigger).

## Consequences

- `voicetrans_core::nmt` keeps two tokenizer families: Marian (unigram SentencePiece + `vocab.json`) and T5
  (SentencePiece, BPE or unigram, `en: ` input prefix, `vi:` output prefix stripped). `load_engine` picks the family
  from the tokenizer file in the model folder, so a later model swap is a catalog change. The NLLB tokenizer is gone.
- Sentence cutting moved into the core (`segmenter.rs`): 0.3 s pre-roll, a 0.5 s pause ends a sentence, a sentence
  is cut at 10 s, partials every 1 s over the last 6 s. Android and the desktop use the same code.
- `scripts/export-nmt.py` exports both translation models; `scripts/build-models.sh` then pre-optimizes them with
  ORT 1.28.2 (`cargo run --example ort_preopt`). A runtime upgrade (sherpa-onnx with a newer ORT) must re-run this.
- The new model release must be uploaded (`scripts/publish-models.py <tag> --upload`) before the apps can download
  the new set: the catalog points at the new release tag.
