"""Score every frozen system once on the fresh entity-disjoint test and write paired comparisons.

Systems (missing checkpoints are skipped and listed in the output):
  tfidf_v1 / tfidf_v2       TF-IDF + logistic regression refit on each snapshot's seed-42 train partition
  hist_mt / hist_st         historical v1 XLM-R checkpoints (5 seeds; single-task uses the HF head)
  repair_v1 / repair_v2     multitask XLM-R, identical configuration on each snapshot (3 seeds)
  matched_mt / matched_st   matched multitask vs shared-head single-task on the MAiDE-up common-label subset
  mbert_v1 / mdeberta_v1    multitask mBERT / mDeBERTa-v3, same configuration/split/seeds as repair_v1 (encoder controls)
  extra systems             reports/extra-systems/predictions/*.json (char TF-IDF, frozen-encoder
                            probes, zero-shot LLM, zero-shot detectors); secondary comparisons only

Usage: PYTHONPATH=src .venv312/bin/python scripts/evaluate_fresh_test.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from reviewguard.data.pipeline import load_unified_records
from reviewguard.ml.datasets import AUTHENTICITY_LABELS, SENTIMENT_LABELS
from reviewguard.training.baseline import ClassicalBaselineTrainer
from reviewguard.training.splits import split_unified_records

ROOT = Path(__file__).resolve().parents[1]
FRESH = ROOT / "data/processed/fresh_test"
MANIFEST = ROOT / "reports/fresh-test/manifest.json"
COMPONENTS = ("perekrestok", "wildberries", "rureviews", "maide_up")
SENT3 = list(SENTIMENT_LABELS)
BINARY = ["negative", "positive"]
PROV = list(AUTHENTICITY_LABELS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fresh() -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text())
    rows: list[dict[str, Any]] = []
    for name in COMPONENTS:
        path = FRESH / f"{name}.jsonl"
        if sha256_file(path) != manifest["components"][name]["sha256"]:
            raise SystemExit(f"{path} does not match the frozen manifest")
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            row["_component"] = name
            rows.append(row)
    return rows


def encode_batches(tokenizer, texts: list[str], max_length: int, device: str, size: int = 32):
    for start in range(0, len(texts), size):
        enc = tokenizer(texts[start : start + size], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        yield {k: v.to(device) for k, v in enc.items() if k in {"input_ids", "attention_mask"}}


def predict_checkpoint(path: Path, texts: list[str], device: str) -> dict[str, list[str]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from reviewguard.ml.modeling import MultiTaskTransformer, SingleTaskTransformer

    metadata = json.loads((path / "metadata.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(path)
    max_length = int(metadata.get("max_length", 192))
    out: dict[str, list[str]] = {}
    with torch.inference_mode():
        if "sentiment_labels" in metadata:
            model, _ = MultiTaskTransformer.from_exported_checkpoint(path)
            model.to(device).eval()
            out = {"sentiment": [], "authenticity": []}
            for enc in encode_batches(tokenizer, texts, max_length, device):
                o = model(**enc)
                out["sentiment"] += [SENT3[i] for i in o.sentiment_logits.argmax(-1).cpu().tolist()]
                out["authenticity"] += [PROV[i] for i in o.authenticity_logits.argmax(-1).cpu().tolist()]
        else:
            labels = list(metadata["labels"])
            task = metadata["task"]
            if metadata.get("model_architecture") == "shared_encoder":
                model, _ = SingleTaskTransformer.from_exported_checkpoint(path)
                model.to(device).eval()
                logits_fn = lambda enc: model(**enc).logits  # noqa: E731
            else:
                model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
                logits_fn = lambda enc: model(**enc).logits  # noqa: E731
            preds: list[str] = []
            for enc in encode_batches(tokenizer, texts, max_length, device):
                preds += [labels[i] for i in logits_fn(enc).argmax(-1).cpu().tolist()]
            out[task] = preds
    return out


def tfidf_predictions(snapshot: Path, texts_rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    split = split_unified_records(load_unified_records(snapshot), random_state=42)
    trainer = ClassicalBaselineTrainer().fit(split["train"])
    preds = trainer.predict(texts_rows)
    return {k: v for k, v in preds.items() if v is not None}


def f1(truth, pred, labels) -> float:
    return float(f1_score(truth, pred, labels=labels, average="macro", zero_division=0))


TASK_VIEWS = {
    # name: (components, label field, label set used for Macro-F1)
    "sentiment_perekrestok": (("perekrestok",), "sentiment_label", SENT3),
    "sentiment_wildberries": (("wildberries",), "sentiment_label", SENT3),
    "sentiment_rureviews": (("rureviews",), "sentiment_label", SENT3),
    "sentiment_ecommerce_pooled": (("perekrestok", "wildberries", "rureviews"), "sentiment_label", SENT3),
    "sentiment_maide_binary": (("maide_up",), "sentiment_label", BINARY),
    "provenance_maide": (("maide_up",), "authenticity_label", PROV),
}


SENTIMENT_VIEWS = [v for v in TASK_VIEWS if v.startswith("sentiment")]
ALL_VIEWS = list(TASK_VIEWS)


def view_indices(rows, view):
    comps, field, _ = TASK_VIEWS[view]
    return [i for i, r in enumerate(rows) if r["_component"] in comps and r.get(field) is not None]


def cluster_of(row: dict[str, Any], i: int) -> str:
    if row["_component"] == "maide_up":
        return f"hotel::{row.get('product_id')}"
    return f"row::{i}"


def score_view(rows, preds_by_seed: list[list[str]], view: str) -> dict[str, Any]:
    _, field, labels = TASK_VIEWS[view]
    idx = view_indices(rows, view)
    truth = [rows[i][field] for i in idx]
    values = [f1(truth, [p[i] for i in idx], labels) for p in preds_by_seed]
    acc = [float(np.mean([p[i] == rows[i][field] for i in idx])) for p in preds_by_seed]
    per_class_recall = {
        lab: float(np.mean([np.mean([p[i] == lab for i in idx if rows[i][field] == lab]) for p in preds_by_seed]))
        for lab in labels
        if any(rows[i][field] == lab for i in idx)
    }
    return {
        "n": len(idx),
        "support": dict(Counter(truth)),
        "macro_f1_mean": float(np.mean(values)),
        "macro_f1_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "macro_f1_by_seed": values,
        "accuracy_mean": float(np.mean(acc)),
        "recall_mean": per_class_recall,
    }


def paired_difference(rows, a: list[list[str]], b: list[list[str]], view: str, replicates: int, seed: int) -> dict[str, Any]:
    _, field, labels = TASK_VIEWS[view]
    idx = view_indices(rows, view)
    truth = np.array([rows[i][field] for i in idx])
    if len(a) == len(b):
        pairs = list(zip(a, b))
    else:  # broadcast a deterministic single system against every seed of the other
        pairs = [(x, y) for x in a for y in b]
    pa = [(np.array([x[i] for i in idx]), np.array([y[i] for i in idx])) for x, y in pairs]
    clusters: dict[str, list[int]] = defaultdict(list)
    for k, i in enumerate(idx):
        clusters[cluster_of(rows[i], i)].append(k)
    groups = [np.array(v) for v in clusters.values()]

    def stat(sel: np.ndarray) -> float:
        t = list(truth[sel])
        return float(np.mean([f1(t, list(x[sel]), labels) - f1(t, list(y[sel]), labels) for x, y in pa]))

    observed = stat(np.arange(len(idx)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(stat(np.concatenate([groups[j] for j in pick])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p_two = float(min(1.0, 2 * min(np.mean(np.array(draws) <= 0), np.mean(np.array(draws) >= 0))))
    return {
        "difference": observed,
        "ci95": [float(lo), float(hi)],
        "bootstrap_sign_p": p_two,
        "pairs": len(pa),
        "clusters": len(groups),
        "replicates": replicates,
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for k, key in enumerate(order):
        running = max(running, min(1.0, (m - k) * pvalues[key]))
        out[key] = running
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/fresh-test/results.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/fresh_test/predictions_cache.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--skip-checkpoints", action="store_true", help="Score only the TF-IDF systems.")
    parser.add_argument("--extra-dir", type=Path, default=ROOT / "reports/extra-systems/predictions")
    args = parser.parse_args()

    rows = load_fresh()
    texts = [r["text"] for r in rows]
    cache: dict[str, dict[str, list[str]]] = json.loads(args.cache.read_text()) if args.cache.exists() else {}

    def cached(key: str, fn) -> dict[str, list[str]]:
        if key not in cache:
            cache[key] = fn()
            args.cache.write_text(json.dumps(cache))
        return cache[key]

    systems: dict[str, dict[str, list[list[str]]]] = defaultdict(lambda: defaultdict(list))
    missing: list[str] = []
    for name, snap in (("tfidf_v1", "joint_reviews.article30k.jsonl"), ("tfidf_v2", "joint_reviews.article30k.v2.jsonl")):
        preds = cached(name, lambda snap=snap: tfidf_predictions(ROOT / "data/processed" / snap, rows))
        for task, p in preds.items():
            systems[name][task].append(p)

    checkpoint_sets = {
        "hist_mt": [("models/multiseed/article30k-m2pro/multitask", s) for s in (11, 21, 42, 84, 126)],
        "hist_st": [(f"models/multiseed/article30k-m2pro/single-task-{t}", s) for t in ("sentiment", "authenticity") for s in (11, 21, 42, 84, 126)],
        "repair_v1": [("models/multiseed/repair-paired-v1/multitask", s) for s in (11, 21, 42)],
        "repair_v2": [("models/multiseed/repair-paired-v2/multitask", s) for s in (11, 21, 42)],
        "matched_mt": [("models/multiseed/matched-fresh/multitask", s) for s in (11, 21, 42)],
        "matched_st": [(f"models/multiseed/matched-fresh/single-task-{t}", s) for t in ("sentiment", "authenticity") for s in (11, 21, 42)],
        "mbert_v1": [("models/multiseed/mbert-v1/multitask", s) for s in (11, 21, 42)],
        "mdeberta_v1": [("models/multiseed/mdeberta-v1/multitask", s) for s in (11, 21, 42)],
    }
    for name, items in ({} if args.skip_checkpoints else checkpoint_sets).items():
        for base, seed in items:
            path = ROOT / base / f"seed-{seed}"
            if not (path / "metadata.json").exists():
                missing.append(str(path.relative_to(ROOT)))
                continue
            preds = cached(f"{base}/seed-{seed}", lambda path=path: predict_checkpoint(path, texts, args.device))
            for task, p in preds.items():
                systems[name][task].append(p)
            print(f"scored {base}/seed-{seed}", flush=True)

    extra_files = sorted(args.extra_dir.glob("*.json")) if args.extra_dir.exists() else []
    extra_sha: dict[str, str] = {}
    for path in extra_files:
        payload_extra = json.loads(path.read_text())
        fresh_preds = payload_extra.get("predictions", {}).get("fresh", {})
        if any(len(v) != len(rows) for v in fresh_preds.values()):
            raise SystemExit(f"{path} fresh predictions are not aligned with the fresh test")
        for task, p in fresh_preds.items():
            systems[path.stem][task].append(p)
        extra_sha[path.stem] = sha256_file(path)

    def task_of(view: str) -> str:
        return "authenticity" if view.startswith("provenance") else "sentiment"

    scores = {
        name: {view: score_view(rows, by_task[task_of(view)], view) for view in TASK_VIEWS if by_task.get(task_of(view))}
        for name, by_task in systems.items()
    }

    comparisons_spec = {
        "repair_xlmr_v2_minus_v1": ("repair_v2", "repair_v1", ["sentiment_perekrestok", "sentiment_wildberries", "sentiment_rureviews", "sentiment_ecommerce_pooled", "sentiment_maide_binary", "provenance_maide"]),
        "repair_tfidf_v2_minus_v1": ("tfidf_v2", "tfidf_v1", ["sentiment_perekrestok", "sentiment_wildberries", "sentiment_rureviews", "sentiment_ecommerce_pooled", "sentiment_maide_binary", "provenance_maide"]),
        "matched_mt_minus_st": ("matched_mt", "matched_st", ["sentiment_maide_binary", "provenance_maide"]),
        "historical_mt_minus_st": ("hist_mt", "hist_st", ["sentiment_ecommerce_pooled", "sentiment_maide_binary", "provenance_maide"]),
        "historical_mt_minus_tfidf_v1": ("hist_mt", "tfidf_v1", ["sentiment_ecommerce_pooled", "provenance_maide"]),
        # secondary (not in the Holm family): encoder, feature and zero-shot controls vs repair_v1 XLM-R
        "encoder_mbert_minus_xlmr_v1": ("mbert_v1", "repair_v1", ALL_VIEWS),
        "encoder_mdeberta_minus_xlmr_v1": ("mdeberta_v1", "repair_v1", ALL_VIEWS),
        "char_tfidf_v2_minus_v1": ("char_tfidf_v2", "char_tfidf_v1", ALL_VIEWS),
        "char_tfidf_v1_minus_word_tfidf_v1": ("char_tfidf_v1", "tfidf_v1", ALL_VIEWS),
        "probe_e5_minus_xlmr_v1": ("probe_e5", "repair_v1", ALL_VIEWS),
        "probe_bge_minus_xlmr_v1": ("probe_bge", "repair_v1", ALL_VIEWS),
        "llm_qwen7b_minus_xlmr_v1": ("llm_qwen7b_zeroshot", "repair_v1", SENTIMENT_VIEWS),
        "detector_fast_detectgpt_minus_xlmr_v1": ("detector_fast_detectgpt", "repair_v1", ["provenance_maide"]),
        "detector_binoculars_minus_xlmr_v1": ("detector_binoculars", "repair_v1", ["provenance_maide"]),
    }
    comparisons: dict[str, Any] = {}
    for key, (a, b, views) in comparisons_spec.items():
        for view in views:
            ta = systems.get(a, {}).get(task_of(view))
            tb = systems.get(b, {}).get(task_of(view))
            if ta and tb:
                comparisons[f"{key}:{view}"] = paired_difference(rows, ta, tb, view, args.replicates, seed=20261126)
    primary = [k for k in comparisons if k.startswith(("repair_xlmr", "matched_mt")) and "pooled" not in k]
    adjusted = holm({k: comparisons[k]["bootstrap_sign_p"] for k in primary}) if primary else {}
    for k, v in adjusted.items():
        comparisons[k]["holm_p_primary_family"] = v

    payload = {
        "kind": "fresh_test_evaluation",
        "manifest_sha256": sha256_file(MANIFEST),
        "code_sha256": sha256_file(Path(__file__)),
        "missing_checkpoints": missing,
        "extra_prediction_files_sha256": extra_sha,
        "seeds_per_system": {k: {t: len(v) for t, v in d.items()} for k, d in systems.items()},
        "scores": scores,
        "comparisons": comparisons,
        "primary_family": primary,
        "bootstrap": "paired; resamples test records (MAiDE-up: hotel clusters); seed-matched pairs averaged; percentile 95% CI",
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
