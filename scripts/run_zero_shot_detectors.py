"""Zero-shot machine-text detectors for the provenance task (block 3).

  Fast-DetectGPT (analytic, Bao et al. 2024): sampling/scoring model = Qwen2.5-1.5B.
      score = (sum log p(x_t) - sum mu_t) / sqrt(sum var_t); higher = more machine-like.
  Binoculars (Hans et al. 2024): observer Qwen2.5-1.5B, performer Qwen2.5-1.5B-Instruct.
      score = log-PPL(performer) / cross-PPL(observer, performer); lower = more machine-like.

Scores every record with an authenticity label in the v1 seed-42 validation and
test partitions and in the frozen fresh test. The decision threshold is chosen
on v1 validation (max Macro-F1); AUROC is threshold-free. No training data is used.

Usage: PYTHONPATH=src .venv312/bin/python scripts/run_zero_shot_detectors.py --device mps
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_extra_baselines import load_fresh_rows, v1_split, write_system  # noqa: E402

OBSERVER = ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323")
PERFORMER = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
FIELD = "authenticity_label"


def score_texts(texts: list[str], device: str, max_tokens: int) -> dict[str, list[float]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device == "mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(OBSERVER[0], revision=OBSERVER[1])
    obs = AutoModelForCausalLM.from_pretrained(OBSERVER[0], revision=OBSERVER[1], dtype=dtype).to(device).eval()
    perf = AutoModelForCausalLM.from_pretrained(PERFORMER[0], revision=PERFORMER[1], dtype=dtype).to(device).eval()
    fast, bino = [], []
    with torch.inference_mode():
        for k, text in enumerate(texts):
            ids = tok(text, return_tensors="pt", truncation=True, max_length=max_tokens)["input_ids"]
            if tok.bos_token_id is not None:
                ids = torch.cat([torch.tensor([[tok.bos_token_id]]), ids], dim=1)
            else:  # Qwen has no BOS: condition the first token on the end-of-text token
                ids = torch.cat([torch.tensor([[tok.eos_token_id]]), ids], dim=1)
            ids = ids.to(device)
            target = ids[:, 1:]
            lo = obs(ids).logits[:, :-1].float().log_softmax(-1)
            lp = perf(ids).logits[:, :-1].float().log_softmax(-1)
            # Fast-DetectGPT, analytic criterion with the observer as sampling & scoring model
            ll = lo.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            p = lo.exp()
            mu = (p * lo).sum(-1)
            var = (p * lo.square()).sum(-1) - mu.square()
            fast.append(float((ll.sum() - mu.sum()) / var.sum().clamp(min=1e-6).sqrt()))
            # Binoculars: performer log-perplexity over observer->performer cross-perplexity
            log_ppl = -lp.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean()
            x_ppl = -(lo.exp() * lp).sum(-1).mean()
            bino.append(float(log_ppl / x_ppl))
            if k % 200 == 0:
                print(f"  scored {k}/{len(texts)}", flush=True)
    return {"fast_detectgpt": fast, "binoculars": bino}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    start = time.time()
    split = v1_split()
    sets = {"v1_valid": split["valid"], "v1_test": split["test"], "fresh": load_fresh_rows()}
    idx = {s: [i for i, r in enumerate(rows) if r.get(FIELD) is not None] for s, rows in sets.items()}
    flat = [(s, i) for s in sets for i in idx[s]]
    print(f"scoring {len(flat)} labelled records", flush=True)
    raw = score_texts([sets[s][i]["text"] for s, i in flat], args.device, args.max_tokens)

    for det, higher_is_machine in (("fast_detectgpt", True), ("binoculars", False)):
        by_set = {s: {} for s in sets}
        for (s, i), v in zip(flat, raw[det]):
            by_set[s][i] = v if higher_is_machine else -v  # oriented: higher = more machine-like
        truth = {s: [sets[s][i][FIELD] for i in idx[s]] for s in sets}
        val_scores = np.array([by_set["v1_valid"][i] for i in idx["v1_valid"]])
        best = None
        for thr in np.unique(np.quantile(val_scores, np.linspace(0.01, 0.99, 197))):
            pred = ["fake" if v >= thr else "authentic" for v in val_scores]
            f = f1_score(truth["v1_valid"], pred, average="macro", zero_division=0)
            if best is None or f > best[0]:
                best = (float(f), float(thr))
        thr = best[1]
        preds, summary = {}, {"threshold_oriented": thr, "valid_macro_f1": round(best[0], 4)}
        for s, rows in sets.items():
            labels: list[str | None] = [None] * len(rows)
            for i in idx[s]:
                labels[i] = "fake" if by_set[s][i] >= thr else "authentic"
            preds[s] = {"authenticity": labels}
            y = [1 if t == "fake" else 0 for t in truth[s]]
            scores = [by_set[s][i] for i in idx[s]]
            summary[s] = {
                "n": len(y),
                "auroc": round(float(roc_auc_score(y, scores)), 4) if len(set(y)) == 2 else None,
                "macro_f1_at_valid_threshold": round(
                    float(f1_score(truth[s], [labels[i] for i in idx[s]], average="macro", zero_division=0)), 4
                ),
            }
        write_system(
            f"detector_{det}",
            {
                "system": f"detector_{det}",
                "kind": f"zero-shot {det}; observer {OBSERVER[0]}@{OBSERVER[1]}"
                + (f", performer {PERFORMER[0]}@{PERFORMER[1]}" if det == "binoculars" else "")
                + f"; max_tokens={args.max_tokens}; threshold chosen on v1 validation",
                "summary": summary,
                "scores_oriented_higher_is_machine": {s: [by_set[s].get(i) for i in range(len(rows))] for s, rows in sets.items()},
                "predictions": preds,
                "seconds": round(time.time() - start, 1),
            },
        )
        print(det, json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
