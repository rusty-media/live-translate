#!/usr/bin/env bash
""":"
# Self-bootstrapping launcher: runs this script inside build/nmt-venv (Python 3.12: torch has no wheels for newer).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/build/nmt-venv"
PY="$VENV/bin/python3"

if [ ! -f "$PY" ]; then
    echo "Creating virtual environment at $VENV..."
    if command -v uv >/dev/null 2>&1; then
        uv venv -p 3.12 "$VENV"
        VIRTUAL_ENV="$VENV" uv pip install -r "$ROOT/scripts/nmt-requirements.txt"
    else
        python3.12 -m venv "$VENV"
        "$VENV/bin/pip" install --upgrade pip
        "$VENV/bin/pip" install -r "$ROOT/scripts/nmt-requirements.txt"
    fi
fi

exec "$PY" "$0" "$@"
"""
"""
Builds the three translation models the apps download, into build/models/nmt/ (chosen 2026-12-24 by
build/bench, see docs/superpowers/specs/2026-12-24-unified-models.md):
- envit5 (English): VietAI/envit5-translation (T5 base, 275M, OpenRAIL) -> ONNX -> int8 ~316 MB. Input `en: <text>`,
  output `vi: <text>`. FLORES-200 devtest[:200] chrF++ 60.9 fp32 (NLLB-600M: 57.4) and clearly better on spoken lines.
- hachimi-zh-vi (Chinese): ngocdang83/HachimiMT-60-zh-vi (Marian, 57M, 8+2 layers, CC-BY-4.0) -> ONNX -> int8 ~82 MB.
  FLORES chrF++ 40.3 (OPUS-MT zh-vi: 29.8), much better on drama dialogue, about 3x faster.
- opus-mt-ja-en (Japanese): Helsinki-NLP/opus-mt-ja-en (Marian, 6+6 layers, Apache-2.0) -> ONNX -> int8. It outputs
  English, which envit5 then translates (there is no direct ja-vi model); the apps chain the two the same way.
Then writes meta.json files, the tokenizer/translation goldens and runs a quality check on FLORES devtest.
scripts/build-models.sh then rewrites the ONNX files with the apps' ONNX Runtime graph optimizations (ort_preopt).
Usage: scripts/export-nmt.py [--goldens-only]   (needs network for Hugging Face and FLORES on the first run)
"""
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

try:  # Behind TLS-inspecting proxies, trust the OS certificate store.
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "build" / "models"
EN_DIR = ASSETS_DIR / "nmt" / "envit5"
ZH_DIR = ASSETS_DIR / "nmt" / "hachimi-zh-vi"
JA_DIR = ASSETS_DIR / "nmt" / "opus-mt-ja-en"
WORK = ROOT / "build" / "nmt-work"
TEST_RES_DIR = ROOT / "app" / "src" / "test" / "resources" / "nmt"
ANDR_ASSETS_DIR = ROOT / "app" / "src" / "androidTest" / "assets" / "nmt"
EN_HF = "VietAI/envit5-translation"
ZH_HF = "ngocdang83/HachimiMT-60-zh-vi"
JA_HF = "Helsinki-NLP/opus-mt-ja-en"
EN_PREFIX = "en: "

# Suite lines from spike
SUITE_EN = [
    ("en01", "It runs in under two hundred milliseconds."),
    ("en02", "I didn't mean to hurt you, but you left me no choice."),
    ("en03", "The board approved the merger yesterday despite the shareholders' objections."),
    ("en04", "So what we're gonna do is take this one and put it over there."),
    ("en05", "He was supposed to call me back an hour ago and I still haven't heard anything from him, which is really starting to worry me."),
    ("en06", "Don't beat around the bush, just tell me what happened."),
    ("en07", "You're telling me you drove all the way here just to return my umbrella?"),
    ("en08", "If you don't subscribe, you'll miss next week's episode."),
    ("en09", "My social battery runs out really quickly."),
    ("en10", "Honestly, I'm not even mad, I'm just disappointed."),
]

SUITE_ZH = [
    ("zh01", "大人，属下有一事相求。"),
    ("zh02", "你今天吃饭了吗？"),
    ("zh03", "这个项目的进度比我们预期的要慢很多。"),
    ("zh04", "我真的不知道该怎么办了。"),
    ("zh05", "我觉得这件事情我们应该再考虑一下，不要急着做决定。"),
    ("zh06", "陛下，草民不敢。"),
    ("zh07", "来人，把他给我拿下！"),
    ("zh08", "你别以为我不知道你在背后搞什么鬼。"),
    ("zh09", "这家店的火锅特别好吃，下次带你来。"),
    ("zh10", "师父，弟子知错了。"),
]

SUITE_JA = [
    ("ja01", "今日は天気がいいですね。"),
    ("ja02", "もうご飯を食べましたか？"),
    ("ja03", "このプロジェクトは予定よりかなり遅れています。"),
    ("ja04", "どうすればいいのか本当に分からない。"),
    ("ja05", "急いで決めないで、もう少し考えた方がいいと思います。"),
    ("ja06", "お前が裏で何をしているか、知らないとでも思っているのか。"),
    ("ja07", "ここのラーメンは本当に美味しいから、今度一緒に来よう。"),
    ("ja08", "先生、すみませんでした。"),
    ("ja09", "ちょっと待って、まだ準備ができていないの。"),
    ("ja10", "コンピューターの電源を入れてください。"),
]

EDGE_EN = [
    "",
    "   ",
    "OK.",
    "I'm 25 years old — no, 26!",
    "3.5 km/h",
    "COVID-19",
    "e-mail me @ 9:30am",
    "naïve café",
    "Wait... what?!",
    "😀 lol",
]

EDGE_ZH = [
    "我们明天开meeting",
    "１２３",
    "２０２６年１１月９日",
    "你好！！",
    "“引号”",
    "（括号）",
    "一、二、三",
    "😀哈哈",
]

EDGE_JA = [
    "明日meetingがあります",
    "１２３",
    "２０２６年１２月２４日",
    "ｶﾀｶﾅ",
    "えっ！？",
    "「引用」",
    "コーヒー・紅茶",
    "😀はは",
]

REVIEW_FOCUS_LINES = [
    ("rf02_long_en", "EN", "he was supposed to call me back an hour ago and I still haven't heard anything from him which is really starting to worry me because usually he always checks in when he arrives at the hotel especially after such a long and exhausting flight across the country"),
    ("rf05_mixed_zh", "ZH", "我们明天开meeting"),
    ("rf05_mixed_en", "EN", "let's go to the 公司 now"),
    ("rf02_long_zh", "ZH", "他本来应该在一个小时前给我回电话的但是我到现在都还没有收到他的任何消息这真的让我开始感到非常担心了因为平时他到了酒店之后总是会第一时间联系我特别是在经历了这么长时间的跨国飞行之后"),
    ("rf05_mixed_zh2", "ZH", "这个项目的budget还没有approve"),
]


# Quality floors (chrF++ on FLORES devtest[:200], beam 4), measured 2026-12-24 with Python ORT 1.32 on the int8
# exports: envit5 60.9 fp32, Hachimi 40.3 fp32 (int8 within ~0.5). int8 results vary by runtime and CPU, so the device
# tests (NmtEngineGoldenTest) compare by chrF, not exact text.
EN_CHRF_FLOOR = 59.0
ZH_CHRF_FLOOR = 38.5


def check_size(model_name: str, model_dir: Path, max_bytes: int):
    onnx_files = list(model_dir.glob("*.onnx"))
    if list(model_dir.glob("*.onnx_data")):
        raise ValueError(f"Found sibling .onnx_data files in {model_dir}")
    total = sum(f.stat().st_size for f in onnx_files)
    print(f"[{model_name}] Total ONNX size: {total / 1e6:.1f} MB (max {max_bytes / 1e6:.1f} MB)")
    if total > max_bytes:
        raise ValueError(f"[{model_name}] Exceeds size limit: {total} > {max_bytes}")


def export_onnx(model: str, out: Path):
    """Exports a local Hugging Face model directory (never a hub id: the CLI runs without the trust store)."""
    subprocess.run([str(Path(sys.executable).parent / "optimum-cli"), "export", "onnx", "--model", model,
                    "--task", "text2text-generation-with-past", "--no-post-process", str(out)], check=True)


def quantize_and_merge(src: Path, dst: Path):
    """int8 dynamic quantization (per channel, all supported ops incl. Gather), then merge the two decoders."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from optimum.onnx import merge_decoders
    kw = dict(weight_type=QuantType.QInt8, per_channel=True, extra_options={"EnableSubgraph": True})
    quantize_dynamic(src / "encoder_model.onnx", dst / "encoder_model.onnx", **kw)
    quantize_dynamic(src / "decoder_model.onnx", src / "decoder_int8.onnx", **kw)
    quantize_dynamic(src / "decoder_with_past_model.onnx", src / "decoder_with_past_int8.onnx", **kw)
    merge_decoders(decoder=src / "decoder_int8.onnx", decoder_with_past=src / "decoder_with_past_int8.onnx",
                   save_path=dst / "decoder_model_merged.onnx", strict=False)


def past_input_names(decoder: Path):
    import onnx
    m = onnx.load(str(decoder), load_external_data=False)
    return [i.name for i in m.graph.input if i.name.startswith("past_key_values.")]


def export_model(hf_id: str, dst: Path, files, max_bytes: int):
    """Downloads `hf_id`, exports it to ONNX with past, int8-quantizes and merges the decoders into `dst`."""
    dst.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    # Download in this process (TLS trust store above), then export from the local copy.
    src = Path(snapshot_download(hf_id, allow_patterns=["*.json", "*.spm", "*.model", "*.safetensors", "pytorch_model.bin", "*.txt"]))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        export_src = src
        bin_path = src / "pytorch_model.bin"
        if bin_path.exists() and not any(src.glob("*.safetensors")):
            import torch
            staged = tmp_p / "hf"
            staged.mkdir()
            for item in src.iterdir():
                if item.name != "pytorch_model.bin":
                    shutil.copy2(item, staged / item.name)
            state = torch.load(bin_path, map_location="cpu", weights_only=False)
            torch.save(state, staged / "pytorch_model.bin")
            export_src = staged
        export_onnx(str(export_src), tmp_p)
        quantize_and_merge(tmp_p, dst)
        for f in files:
            shutil.copy(tmp_p / f if (tmp_p / f).exists() else src / f, dst / f)
    check_size(hf_id, dst, max_bytes)


def write_meta(dst: Path, meta: dict):
    meta = dict(meta, forcedBos=None, srcLangToken=None, lengthPenalty=1.0, earlyStopping=True,
                pastInputNames=past_input_names(dst / "decoder_model_merged.onnx"))
    (dst / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {dst.name}/meta.json")


def export_en():
    print("\n=== envit5 (EN->VI): export + int8 ===")
    # tokenizer.json is the repo's fast tokenizer, the one the model card uses; the slow T5Tokenizer's legacy mode
    # tokenizes "en:" differently. The apps do not download it (scripts/publish-models.py), only the goldens use it.
    export_model(EN_HF, EN_DIR, ("spiece.model", "tokenizer.json", "config.json", "generation_config.json",
                                 "tokenizer_config.json", "special_tokens_map.json"), 340 * 1000 * 1000)
    # T5: pad 0 is also the decoder start; eos 1, unk 2. 12 decoder layers, 12 heads of 64.
    write_meta(EN_DIR, {"model": "envit5-translation", "eos": 1, "pad": 0, "unk": 2, "decoderStart": 0,
                        "badWords": [], "forcedEosAtMax": False, "numLayers": 12, "numHeads": 12, "headDim": 64})


def export_zh():
    print("\n=== HachimiMT (ZH->VI): export + int8 ===")
    export_model(ZH_HF, ZH_DIR, ("source.spm", "target.spm", "vocab.json", "config.json", "generation_config.json",
                                 "tokenizer_config.json"), 100 * 1000 * 1000)
    # Marian with pad 0 = decoder start (banned from the output), unk 3, eos 2 (forced at the length limit).
    # 2 decoder layers, 8 heads of 64.
    write_meta(ZH_DIR, {"model": "hachimi-zh-vi", "eos": 2, "pad": 0, "unk": 3, "decoderStart": 0,
                        "badWords": [[0]], "forcedEosAtMax": True, "numLayers": 2, "numHeads": 8, "headDim": 64})


def export_ja():
    print("\n=== OPUS-MT (JA->EN): export + int8 ===")
    # Size limit is an estimate (~76M parameters, embeddings stored in both files); not exported yet as of 2026-12-24.
    export_model(JA_HF, JA_DIR, ("source.spm", "target.spm", "vocab.json", "config.json", "generation_config.json",
                                 "tokenizer_config.json"), 170 * 1000 * 1000)
    # Marian with pad 60715 = decoder start (banned from the output), eos 0 (forced at the length limit), unk 1.
    # 6 decoder layers, 8 heads of 64.
    write_meta(JA_DIR, {"model": "opus-mt-ja-en", "eos": 0, "pad": 60715, "unk": 1, "decoderStart": 60715,
                        "badWords": [[60715]], "forcedEosAtMax": True, "numLayers": 6, "numHeads": 8, "headDim": 64})


def flores_lines(split: str, lang: str):
    cache = WORK / f"flores.{split}.{lang}"
    if not cache.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request("https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
                                     headers={"User-Agent": "VoiceTrans/1.0"})
        with urllib.request.urlopen(req) as resp, tarfile.open(fileobj=io.BytesIO(resp.read()), mode="r:gz") as tar:
            for m in tar.getmembers():
                for sp_ in ("dev", "devtest"):
                    for lg in ("eng_Latn", "zho_Hans", "jpn_Jpan", "vie_Latn"):
                        if m.name.endswith(f"{sp_}/{lg}.{sp_}"):
                            (WORK / f"flores.{sp_}.{lg}").write_bytes(tar.extractfile(m).read())
    return [l.rstrip("\n") for l in cache.read_text(encoding="utf-8").splitlines()]


class Models:
    """The int8 models through optimum, with the Hugging Face tokenizers (the Rust core's twins)."""

    def __init__(self):
        from transformers import AutoTokenizer
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
        dirs = {"EN": EN_DIR, "ZH": ZH_DIR, "JA": JA_DIR}
        self.tok = {d: AutoTokenizer.from_pretrained(str(p)) for d, p in dirs.items()}
        self.model = {d: ORTModelForSeq2SeqLM.from_pretrained(str(p), use_cache=True, use_merged=True)
                      for d, p in dirs.items()}

    def encode(self, lang, text):
        return self.tok[lang]((EN_PREFIX if lang == "EN" else "") + text.strip())["input_ids"]

    def decode(self, lang, ids):
        text = self.tok[lang].decode(ids, skip_special_tokens=True).strip()
        return text[3:].strip() if lang == "EN" and text.startswith("vi:") else text

    def translate(self, lang, text, beams=4, max_new_tokens=128):
        """To Vietnamese, like the apps: Japanese goes through English."""
        if lang == "JA":
            text = self.generate("JA", text, beams, max_new_tokens)[0]
            if not text:
                return "", []
            lang = "EN"
        return self.generate(lang, text, beams, max_new_tokens)

    def generate(self, lang, text, beams=4, max_new_tokens=128):
        """One model's own output (English for JA) and its ids."""
        import torch
        x = torch.tensor([self.encode(lang, text)])
        y = self.model[lang].generate(input_ids=x, attention_mask=torch.ones_like(x), num_beams=beams,
                                      max_new_tokens=max_new_tokens)[0].tolist()
        return self.decode(lang, y), y


def generate_goldens(flores_eng, flores_zh, flores_ja):
    print("\n=== Generating Goldens ===")
    TEST_RES_DIR.mkdir(parents=True, exist_ok=True)
    ANDR_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    m = Models()
    cases = [(cid, "EN", t) for cid, t in SUITE_EN] + [(cid, "ZH", t) for cid, t in SUITE_ZH] \
        + [(cid, "JA", t) for cid, t in SUITE_JA] + REVIEW_FOCUS_LINES
    translations = []
    for cid, lang, text in cases:
        final_str, final_ids = m.translate(lang, text, 4, 128)
        # The tokenizer goldens decode the language's own model output: English for Japanese.
        step_str, step_ids = m.generate(lang, text, 4, 128) if lang == "JA" else (final_str, final_ids)
        draft_str, _ = m.translate(lang, text, 1, 64)
        translations.append({"id": cid, "lang": lang, "text": text, "final": final_str, "draft": draft_str,
                             "_step": step_str, "_step_ids": step_ids})
        print(f"[{cid}] FINAL: {final_str} | DRAFT: {draft_str}")

    clean = [{k: v for k, v in t.items() if not k.startswith("_")} for t in translations]
    (ANDR_ASSETS_DIR / "translations.json").write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")

    # Blank input is answered before tokenizing (TextEngine), so it is not a tokenizer case.
    for lang, name, corpus in (("EN", "envit5", [t for _, t in SUITE_EN] + EDGE_EN + flores_eng),
                               ("ZH", "hachimi-zh-vi", [t for _, t in SUITE_ZH] + EDGE_ZH + flores_zh),
                               ("JA", "opus-mt-ja-en", [t for _, t in SUITE_JA] + EDGE_JA + flores_ja)):
        gold = {
            "encode": [{"text": t, "ids": m.encode(lang, t)} for t in corpus if t.strip()],
            "decode": [{"ids": t["_step_ids"], "text": t["_step"]} for t in translations if t["lang"] == lang],
        }
        (TEST_RES_DIR / f"tokenizer-{name}.json").write_text(json.dumps(gold, indent=2, ensure_ascii=False), encoding="utf-8")
    for old in ("tokenizer-nllb-600m.json", "tokenizer-opus-zh-vi.json"):
        (TEST_RES_DIR / old).unlink(missing_ok=True)
    print("Wrote translations.json and tokenizer goldens")


def quality_check(n=200):
    """chrF++ against the FLORES-200 devtest references; fails below the floors measured for this recipe."""
    print(f"\n=== Quality check: FLORES-200 devtest, first {n} lines, beam 4 ===")
    import sacrebleu
    ref = flores_lines("devtest", "vie_Latn")[:n]
    m = Models()
    scores = {}
    for lang, flores in (("EN", "eng_Latn"), ("ZH", "zho_Hans"), ("JA", "jpn_Jpan")):
        hyp = [m.translate(lang, t)[0] for t in flores_lines("devtest", flores)[:n]]
        scores[lang] = sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score
    print(f"chrF++ EN->VI (envit5): {scores['EN']:.2f}   ZH->VI (Hachimi): {scores['ZH']:.2f}   "
          f"JA->EN->VI (OPUS + envit5, no floor set yet): {scores['JA']:.2f}")
    if scores["EN"] < EN_CHRF_FLOOR or scores["ZH"] < ZH_CHRF_FLOOR:
        raise ValueError(f"Quality below floor (envit5 >= {EN_CHRF_FLOOR}, Hachimi >= {ZH_CHRF_FLOOR})")
    print("Quality check PASSED")


def main():
    # --goldens-only: models already exported into build/models/nmt; regenerate goldens and re-check quality.
    if "--goldens-only" not in sys.argv:
        export_zh()
        export_en()
        export_ja()
    generate_goldens(flores_lines("dev", "eng_Latn")[:300], flores_lines("dev", "zho_Hans")[:300],
                     flores_lines("dev", "jpn_Jpan")[:300])
    quality_check()
    print("\n=== Model export and golden generation complete! ===")


if __name__ == "__main__":
    main()
