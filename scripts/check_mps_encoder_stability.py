"""Check that pretrained encoders give the same hidden states on Apple MPS as on CPU.

Runs each encoder three times on MPS and once on CPU over a fixed batch of corpus
texts and reports max |MPS - CPU| of the last hidden state. Used to justify the
encoder control: mDeBERTa-v3 was erratic on MPS during smoke tests, so the
fine-tuned encoder control uses mBERT. Writes reports/extra-systems/mps_encoder_stability.json.

Usage: PYTHONPATH=src .venv312/bin/python scripts/check_mps_encoder_stability.py
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from reviewguard.ml.compat import patch_deberta_v2_for_mps

ROOT = Path(__file__).resolve().parents[1]
ENCODERS = {
    "xlm-roberta-base": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    "mbert": ("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    "mdeberta-v3-base": ("microsoft/mdeberta-v3-base", "a0484667b22365f84929a935b5e50a51f71f159d"),
}


def main() -> int:
    patch_deberta_v2_for_mps()
    texts = []
    for line in (ROOT / "data/processed/joint_reviews.article30k.jsonl").open(encoding="utf-8"):
        texts.append(json.loads(line)["text"])
        if len(texts) == 96:
            break
    result = {}
    for key, (name, rev) in ENCODERS.items():
        tok = AutoTokenizer.from_pretrained(name, revision=rev)
        model = AutoModel.from_pretrained(name, revision=rev, dtype=torch.float32).eval()

        def run(device: str) -> torch.Tensor:
            model.to(device)
            outs = []
            with torch.inference_mode():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i : i + 16], truncation=True, max_length=192, padding="max_length", return_tensors="pt")
                    enc = {k: v.to(device) for k, v in enc.items() if k in {"input_ids", "attention_mask"}}
                    outs.append(model(**enc).last_hidden_state[:, 0].float().cpu())
            return torch.cat(outs)

        cpu = run("cpu")
        diffs = [float((run("mps") - cpu).abs().max()) for _ in range(3)]
        result[key] = {"revision": rev, "cls_abs_mean": float(cpu.abs().mean()), "max_abs_mps_minus_cpu": diffs}
        print(key, result[key], flush=True)
        del model
    out = ROOT / "reports/extra-systems/mps_encoder_stability.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": result, "torch": torch.__version__, "platform": platform.platform()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
