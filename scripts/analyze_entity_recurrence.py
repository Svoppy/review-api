"""Score historical v1 models separately on test records whose entity was or was not seen in training.

Reconstructs the historical seed-42 text-grouped split of the original
30,000-record corpus, verifies it against the stored split sizes, refits the
deterministic TF-IDF baseline, and re-scores the saved XLM-R checkpoints.
Each test record is flagged by whether its source-scoped product/hotel ID
(and separately its user ID) occurs in the training partition. Outputs are
aggregate only (no review text, no raw identifiers).

Usage (from repository root):
    PYTHONPATH=src .venv312/bin/python scripts/analyze_entity_recurrence.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from reviewguard.data.pipeline import load_unified_records
from reviewguard.ml.datasets import AUTHENTICITY_LABELS, SENTIMENT_LABELS
from reviewguard.training.baseline import ClassicalBaselineTrainer
from reviewguard.training.splits import split_unified_records

EXPECTED_SIZES = {"train": 23975, "valid": 3013, "test": 3012}
SEEDS = [11, 21, 42, 84, 126]
TASKS = {
    "sentiment": ("sentiment_label", list(SENTIMENT_LABELS)),
    "authenticity": ("authenticity_label", list(AUTHENTICITY_LABELS)),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scoped(record: dict[str, Any], field: str) -> str | None:
    value = record.get(field)
    if value is None or str(value).strip() == "":
        return None
    return f"{record['source']}::{value}"


def macro_f1(truth: list[str], pred: list[str], labels: list[str]) -> float:
    return float(f1_score(truth, pred, labels=labels, average="macro", zero_division=0))


def predict_multitask(checkpoint: Path, records: list[dict[str, Any]], device: str) -> dict[str, list[str]]:
    import torch
    from transformers import AutoTokenizer

    from reviewguard.ml.modeling import MultiTaskTransformer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model, metadata = MultiTaskTransformer.from_exported_checkpoint(checkpoint)
    model.to(device).eval()
    max_length = int(metadata.get("max_length", 192))
    out: dict[str, list[str]] = {"sentiment": [], "authenticity": []}
    with torch.inference_mode():
        for start in range(0, len(records), 32):
            batch = [r["text"] for r in records[start : start + 32]]
            enc = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items() if k in {"input_ids", "attention_mask"}}
            outputs = model(**enc)
            out["sentiment"].extend(SENTIMENT_LABELS[i] for i in outputs.sentiment_logits.argmax(-1).cpu().tolist())
            out["authenticity"].extend(
                AUTHENTICITY_LABELS[i] for i in outputs.authenticity_logits.argmax(-1).cpu().tolist()
            )
    del model
    return out


def predict_single_task(checkpoint: Path, records: list[dict[str, Any]], device: str) -> list[str]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    metadata = json.loads((checkpoint / "metadata.json").read_text())
    labels = list(metadata["labels"])
    max_length = int(metadata.get("max_length", 192))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
    preds: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(records), 32):
            batch = [r["text"] for r in records[start : start + 32]]
            enc = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items() if k in {"input_ids", "attention_mask"}}
            preds.extend(labels[i] for i in model(**enc).logits.argmax(-1).cpu().tolist())
    del model
    return preds


def cluster_bootstrap_difference(
    truth: list[str],
    preds_by_seed: list[list[str]],
    flags: list[bool],
    clusters: list[str],
    labels: list[str],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Seen-minus-unseen Macro-F1, seed-averaged, resampling entity clusters within each stratum."""
    truth_arr = np.array(truth)
    pred_arr = [np.array(p) for p in preds_by_seed]
    idx_by_cluster: dict[tuple[bool, str], list[int]] = defaultdict(list)
    for i, (flag, cluster) in enumerate(zip(flags, clusters)):
        idx_by_cluster[(flag, cluster)].append(i)
    strata = {
        flag: [np.array(v) for (f, _), v in idx_by_cluster.items() if f == flag] for flag in (True, False)
    }

    def stat(seen_idx: np.ndarray, unseen_idx: np.ndarray) -> float:
        values = []
        for p in pred_arr:
            values.append(
                macro_f1(list(truth_arr[seen_idx]), list(p[seen_idx]), labels)
                - macro_f1(list(truth_arr[unseen_idx]), list(p[unseen_idx]), labels)
            )
        return float(np.mean(values))

    seen_all = np.concatenate(strata[True])
    unseen_all = np.concatenate(strata[False])
    observed = stat(seen_all, unseen_all)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        seen_pick = rng.integers(0, len(strata[True]), len(strata[True]))
        unseen_pick = rng.integers(0, len(strata[False]), len(strata[False]))
        seen_idx = np.concatenate([strata[True][j] for j in seen_pick])
        unseen_idx = np.concatenate([strata[False][j] for j in unseen_pick])
        draws.append(stat(seen_idx, unseen_idx))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "observed_seen_minus_unseen": observed,
        "ci95": [float(lo), float(hi)],
        "replicates": replicates,
        "seen_clusters": len(strata[True]),
        "unseen_clusters": len(strata[False]),
    }


def summarize(
    name: str,
    task: str,
    test: list[dict[str, Any]],
    preds_by_seed: list[list[str]],
    product_seen: list[bool],
    user_seen: list[bool | None],
    replicates: int,
) -> dict[str, Any]:
    field, labels = TASKS[task]
    rows = [i for i, r in enumerate(test) if r.get(field) is not None]
    truth_all = [test[i][field] for i in rows]
    result: dict[str, Any] = {
        "model": name,
        "task": task,
        "seeds": len(preds_by_seed),
        "overall_macro_f1_mean": float(
            np.mean([macro_f1(truth_all, [p[i] for i in rows], labels) for p in preds_by_seed])
        ),
        "overall_macro_f1_by_seed": [macro_f1(truth_all, [p[i] for i in rows], labels) for p in preds_by_seed],
    }

    def block(subset: list[int], flags: list[bool], clusters: list[str]) -> dict[str, Any]:
        truth = [test[i][field] for i in subset]
        preds = [[p[i] for i in subset] for p in preds_by_seed]
        out: dict[str, Any] = {}
        for flag, key in ((True, "seen"), (False, "unseen")):
            sel = [k for k, f in enumerate(flags) if f == flag]
            t = [truth[k] for k in sel]
            out[key] = {
                "n": len(sel),
                "class_support": dict(Counter(t)),
                "macro_f1_mean": float(np.mean([macro_f1(t, [pp[k] for k in sel], labels) for pp in preds]))
                if sel
                else None,
                "accuracy_mean": float(
                    np.mean([np.mean([pp[k] == truth[k] for k in sel]) for pp in preds])
                )
                if sel
                else None,
            }
        if out["seen"]["n"] and out["unseen"]["n"]:
            out["difference"] = cluster_bootstrap_difference(
                truth, preds, flags, clusters, labels, replicates, seed=42
            )
        return out

    with_product = [i for i in rows if scoped(test[i], "product_id") is not None]
    result["product_id"] = {
        "all_sources_with_product_id": block(
            with_product,
            [product_seen[i] for i in with_product],
            [scoped(test[i], "product_id") for i in with_product],
        ),
        "by_source": {},
    }
    for source in sorted({test[i]["source"] for i in with_product}):
        subset = [i for i in with_product if test[i]["source"] == source]
        result["product_id"]["by_source"][source] = block(
            subset, [product_seen[i] for i in subset], [scoped(test[i], "product_id") for i in subset]
        )
    with_user = [i for i in rows if user_seen[i] is not None]
    if with_user:
        result["user_id"] = block(
            with_user,
            [bool(user_seen[i]) for i in with_user],
            [scoped(test[i], "user_id") for i in with_user],  # resample reviewers, the unit that defines the strata
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/joint_reviews.article30k.jsonl"))
    parser.add_argument("--models-root", type=Path, default=Path("models/multiseed/article30k-m2pro"))
    parser.add_argument("--output", type=Path, default=Path("reports/entity-recurrence/v1_seen_unseen.json"))
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--skip-transformers", action="store_true")
    parser.add_argument("--extra-dir", type=Path, default=Path("reports/extra-systems/predictions"))
    args = parser.parse_args()

    random.seed(42)
    records = load_unified_records(args.input)
    split = split_unified_records(records, random_state=42)
    sizes = {k: len(v) for k, v in split.items()}
    if sizes != EXPECTED_SIZES:
        raise SystemExit(f"Split mismatch: {sizes} != {EXPECTED_SIZES}")
    train, test = split["train"], split["test"]
    train_products = {scoped(r, "product_id") for r in train} - {None}
    train_users = {scoped(r, "user_id") for r in train} - {None}
    product_seen = [scoped(r, "product_id") in train_products for r in test]
    user_seen: list[bool | None] = [
        (scoped(r, "user_id") in train_users) if scoped(r, "user_id") is not None else None for r in test
    ]

    results: list[dict[str, Any]] = []
    stored_check: dict[str, Any] = {}

    baseline = ClassicalBaselineTrainer().fit(train)
    base_pred = baseline.predict(test)
    for task in TASKS:
        results.append(summarize("tfidf_logreg", task, test, [base_pred[task]], product_seen, user_seen, args.replicates))

    if not args.skip_transformers:
        mt_preds: dict[str, list[list[str]]] = {"sentiment": [], "authenticity": []}
        st_preds: dict[str, list[list[str]]] = {"sentiment": [], "authenticity": []}
        for seed in SEEDS:
            out = predict_multitask(args.models_root / "multitask" / f"seed-{seed}", test, args.device)
            for task in TASKS:
                mt_preds[task].append(out[task])
            for task in TASKS:
                field = TASKS[task][0]
                labelled = [r for r in test if r.get(field) is not None]
                p = predict_single_task(args.models_root / f"single-task-{task}" / f"seed-{seed}", labelled, args.device)
                it = iter(p)
                st_preds[task].append([next(it) if r.get(field) is not None else "" for r in test])
            print(f"scored seed {seed}", flush=True)
        for task in TASKS:
            results.append(summarize("multitask_xlmr", task, test, mt_preds[task], product_seen, user_seen, args.replicates))
            results.append(summarize("single_task_xlmr", task, test, st_preds[task], product_seen, user_seen, args.replicates))

        # Stage-3 paired XLM-R and the mBERT encoder control: same config, split and seeds.
        for label, root in (
            ("multitask_xlmr_repair_v1", Path("models/multiseed/repair-paired-v1/multitask")),
            ("multitask_mbert_v1", Path("models/multiseed/mbert-v1/multitask")),
            ("multitask_mdeberta_v1", Path("models/multiseed/mdeberta-v1/multitask")),
        ):
            paths = [root / f"seed-{seed}" for seed in (11, 21, 42) if (root / f"seed-{seed}" / "metadata.json").exists()]
            if not paths:
                continue
            preds = {"sentiment": [], "authenticity": []}
            for path in paths:
                out = predict_multitask(path, test, args.device)
                for task in TASKS:
                    preds[task].append(out[task])
            for task in TASKS:
                results.append(summarize(label, task, test, preds[task], product_seen, user_seen, args.replicates))
            print(f"scored {label} ({len(paths)} seeds)", flush=True)

        for name in ("multitask", "single-task-sentiment", "single-task-authenticity"):
            stored = []
            for seed in SEEDS:
                report = json.loads((args.models_root / name / f"seed-{seed}" / "train_report.json").read_text())
                metrics = report.get("test_metrics", {})
                if name == "multitask":
                    stored.append({t: metrics.get(t, {}).get("macro_f1") for t in ("sentiment", "authenticity")})
                else:
                    task = name.removeprefix("single-task-")
                    stored.append(metrics.get("macro_f1") or metrics.get(task, {}).get("macro_f1"))
            stored_check[name] = stored

    # Extra systems trained on (or never trained on) v1 only; zero-shot systems act as a no-memorisation control.
    extra_sha: dict[str, str] = {}
    for path in sorted(args.extra_dir.glob("*.json")) if args.extra_dir.exists() else []:
        extra = json.loads(path.read_text())
        snapshot = extra.get("train_snapshot")
        if snapshot is not None and Path(snapshot).name != args.input.name:
            continue  # e.g. char_tfidf_v2: its train partition overlaps the v1 test
        for task, preds in extra.get("predictions", {}).get("v1_test", {}).items():
            if len(preds) != len(test):
                raise SystemExit(f"{path} v1_test predictions are not aligned with the reconstructed split")
            results.append(summarize(path.stem, task, test, [preds], product_seen, user_seen, args.replicates))
        extra_sha[path.stem] = sha256_file(path)

    payload = {
        "kind": "entity_recurrence_seen_unseen",
        "extra_prediction_files_sha256": extra_sha,
        "input_path": str(args.input),
        "input_sha256": sha256_file(args.input),
        "code_sha256": sha256_file(Path(__file__)),
        "split": {"random_state": 42, "sizes": sizes},
        "test_flags": {
            "records_with_product_id": sum(1 for r in test if scoped(r, "product_id")),
            "product_seen_in_train": sum(product_seen),
            "records_with_user_id": sum(1 for u in user_seen if u is not None),
            "user_seen_in_train": sum(1 for u in user_seen if u),
        },
        "bootstrap": "entity-cluster bootstrap within seen and unseen strata; seed-averaged statistic",
        "stored_test_macro_f1_for_verification": stored_check,
        "results": results,
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
