"""Runs in GitHub Actions: converts OPUS-MT to quantized ONNX, packs it into assets and test-translates."""
import json, shutil, subprocess, sys, unicodedata
from pathlib import Path
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
from onnxruntime.quantization import QuantType, quantize_dynamic
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import MarianMTModel, MarianTokenizer

ASSETS = Path("app/src/main/assets/mt")
MODELS = {
    "en": ("Helsinki-NLP/opus-mt-en-he", "Good morning. Where is the train station?"),
    "he": ("Helsinki-NLP/opus-mt-tc-big-he-en", "בוקר טוב. איפה תחנת הרכבת?"),
}

def translate(out, text):
    vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
    words = {i: w for w, i in vocab.items()}
    pad, eos = map(int, (out / "ids.txt").read_text().split())
    sp = spm.SentencePieceProcessor(model_file=str(out.parent / f"{out.name}.spm"))
    pieces = sp.encode(unicodedata.normalize("NFKC", text), out_type=str)
    ids = np.array([[vocab.get(p, vocab["<unk>"]) for p in pieces] + [eos]], dtype=np.int64)
    mask = np.ones_like(ids)
    encoder = ort.InferenceSession(str(out / "encoder.onnx"))
    decoder = ort.InferenceSession(str(out / "decoder.onnx"))
    hidden = encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    result = [pad]
    for _ in range(200):
        logits = decoder.run(["logits"], {
            "input_ids": np.array([result], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "encoder_attention_mask": mask,
        })[0][0, -1]
        logits[pad] = -np.inf
        best = int(logits.argmax())
        if best == eos:
            break
        result.append(best)
    return "".join(words[i] for i in result[1:]).replace("▁", " ").strip()

def fetch(repo, target):
    """Downloads a model and re-saves it locally with PyTorch weights, whatever format the repo has."""
    source = Path(snapshot_download(repo, ignore_patterns=["*.ot", "rust_model*", "flax*", "*.msgpack"]))
    print(f"{repo} files: {sorted(f.name for f in source.iterdir())}", flush=True)
    has_pt = (source / "model.safetensors").exists() or (source / "pytorch_model.bin").exists()
    if not has_pt:  # TensorFlow weights only
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "tensorflow-cpu==2.17.1", "tf-keras==2.17.0"], check=True)
    MarianMTModel.from_pretrained(source, from_tf=not has_pt).save_pretrained(target)
    MarianTokenizer.from_pretrained(source).save_pretrained(target)

for lang, (repo, sample) in MODELS.items():
    raw, out = Path(f"/tmp/onnx-{lang}"), ASSETS / lang
    out.mkdir(parents=True, exist_ok=True)
    local = Path(f"/tmp/model-{lang}")
    fetch(repo, local)
    subprocess.run(["optimum-cli", "export", "onnx", "--model", str(local),
                    "--task", "text2text-generation", str(raw)], check=True)
    for name in ("encoder", "decoder"):
        quantize_dynamic(raw / f"{name}_model.onnx", out / f"{name}.onnx",
                         op_types_to_quantize=["MatMul", "Gather"], per_channel=True,
                         reduce_range=False, weight_type=QuantType.QInt8)
    shutil.copy(hf_hub_download(repo, "vocab.json"), out / "vocab.json")
    source = hf_hub_download(repo, "source.spm")
    shutil.copy(source, ASSETS / f"{lang}.spm")
    sp = spm.SentencePieceProcessor(model_file=source)
    with open(out / "pieces.tsv", "w", encoding="utf-8") as f:
        for i in range(sp.get_piece_size()):
            if not (sp.is_control(i) or sp.is_unknown(i) or sp.is_unused(i)):
                f.write(f"{sp.id_to_piece(i)}\t{sp.get_score(i)}\n")
    config = json.loads((raw / "config.json").read_text())
    (out / "ids.txt").write_text(f"{config['pad_token_id']} {config['eos_token_id']}")
    translation = translate(out, sample)
    print(f"TEST {lang}: {sample} -> {translation}", flush=True)
    if not translation:
        sys.exit(f"empty translation for {lang}")
    (ASSETS / f"{lang}.spm").unlink()  # needed only for the test
    shutil.rmtree(raw)
    shutil.rmtree(local)
