"""Zero-shot LLM sentiment baseline (block 4): Qwen2.5-7B-Instruct (4-bit MLX), run locally.

Constrained choice, no generation: the label is the arg-max next-token log-probability
among the first tokens of "negative" / "neutral" / "positive" after the chat prompt.
Deterministic; no review text leaves the machine.

Three steps (the MLX runtime lives in its own venv so the training env is untouched):
  PYTHONPATH=src .venv312/bin/python scripts/run_llm_zero_shot.py prepare
  .venv-mlx/bin/python scripts/run_llm_zero_shot.py run
  PYTHONPATH=src .venv312/bin/python scripts/run_llm_zero_shot.py collect

Contamination caveat: RuReviews and MAiDE-up are public and may be in the LLM's
pre-training data; Perekrestok/Wildberries fresh components are the cleaner check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "models/extra-systems/llm"
MODEL = ("mlx-community/Qwen2.5-7B-Instruct-4bit", "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed")
LABELS = ["negative", "neutral", "positive"]
MAX_CHARS = 2000
INSTRUCTION = (
    "Classify the overall sentiment of the following customer review. "
    "The review may be in any language. Answer with exactly one word: negative, neutral, or positive.\n\n"
    "Review:\n{text}"
)


def prepare() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_extra_baselines import load_fresh_rows, v1_split

    split = v1_split()
    sets = {"v1_test": split["test"], "fresh": load_fresh_rows()}
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "inputs.jsonl").open("w", encoding="utf-8") as out:
        for s, rows in sets.items():
            for i, r in enumerate(rows):
                if r.get("sentiment_label") is not None:
                    out.write(json.dumps({"set": s, "i": i, "n": len(rows), "text": r["text"][:MAX_CHARS]}, ensure_ascii=False) + "\n")
    print(f"wrote {WORK / 'inputs.jsonl'}")


def run() -> None:
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    model, tok = load(snapshot_download(MODEL[0], revision=MODEL[1]))
    cand = [tok.encode(lab, add_special_tokens=False) for lab in LABELS]
    first = [c[0] for c in cand]
    if len(set(first)) != 3:
        raise SystemExit(f"label first tokens collide: {cand}")
    print("label tokens", dict(zip(LABELS, cand)), flush=True)
    inputs = [json.loads(line) for line in (WORK / "inputs.jsonl").open(encoding="utf-8")]
    out_path = WORK / "outputs.jsonl"
    done = set()
    if out_path.exists():
        done = {(o["set"], o["i"]) for o in map(json.loads, out_path.open(encoding="utf-8"))}
    start = time.time()
    with out_path.open("a", encoding="utf-8") as out:
        for k, row in enumerate(inputs):
            if (row["set"], row["i"]) in done:
                continue
            messages = [{"role": "user", "content": INSTRUCTION.format(text=row["text"])}]
            prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            logits = model(mx.array(prompt)[None])[0, -1].astype(mx.float32)
            logp = logits - mx.logsumexp(logits)
            scores = [float(logp[t]) for t in first]
            out.write(json.dumps({"set": row["set"], "i": row["i"], "logp": scores, "label": LABELS[max(range(3), key=scores.__getitem__)]}) + "\n")
            if k % 100 == 0:
                out.flush()
                rate = (k + 1) / max(time.time() - start, 1e-6)
                print(f"  {k}/{len(inputs)}  {rate:.2f} rows/s", flush=True)
    print("LLM_RUN_DONE", flush=True)


def collect() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_extra_baselines import load_fresh_rows, quick_scores, v1_split, write_system

    split = v1_split()
    sets = {"v1_test": split["test"], "fresh": load_fresh_rows()}
    preds = {s: {"sentiment": [None] * len(rows)} for s, rows in sets.items()}
    mass = []
    for o in map(json.loads, (WORK / "outputs.jsonl").open(encoding="utf-8")):
        preds[o["set"]]["sentiment"][o["i"]] = o["label"]
        mass.append(sum(2.718281828 ** v for v in o["logp"]))
    missing = {s: sum(1 for i, r in enumerate(rows) if r.get("sentiment_label") is not None and preds[s]["sentiment"][i] is None) for s, rows in sets.items()}
    if any(missing.values()):
        raise SystemExit(f"incomplete LLM outputs: {missing}")
    mass.sort()
    write_system(
        "llm_qwen7b_zeroshot",
        {
            "system": "llm_qwen7b_zeroshot",
            "kind": f"zero-shot {MODEL[0]}@{MODEL[1]} via mlx-lm; constrained arg-max over label first tokens; text truncated to {MAX_CHARS} chars",
            "prompt": INSTRUCTION,
            "label_probability_mass_quantiles": {q: round(mass[int(q * (len(mass) - 1))], 4) for q in (0.01, 0.1, 0.5)},
            "quick_macro_f1": quick_scores(sets, preds),
            "predictions": preds,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare", "run", "collect"])
    {"prepare": prepare, "run": run, "collect": collect}[parser.parse_args().step]()
