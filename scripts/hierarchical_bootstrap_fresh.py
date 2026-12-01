"""Seed-and-record (two-level) bootstrap for the fresh-test Transformer comparisons.

The intervals in reports/fresh-test/results.json resample test records (MAiDE-up: hotel
clusters) while holding the three seed pairs fixed, so they omit seed variation. Here each
replicate first resamples the seed pairs with replacement and then the test clusters, and
recomputes the seed-averaged paired Macro-F1 difference. With only three seed pairs the
seed level is coarse; the result is a sensitivity check, not a replacement.

Uses the cached predictions written by evaluate_fresh_test.py (no model inference).
Usage: PYTHONPATH=src .venv312/bin/python scripts/hierarchical_bootstrap_fresh.py
"""

from __future__ import annotations

import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_fresh_test import TASK_VIEWS, cluster_of, f1, holm, load_fresh, paired_difference, sha256_file, view_indices  # noqa: E402

CACHE = ROOT / "data/processed/fresh_test/predictions_cache.json"
OUT = ROOT / "reports/fresh-test/hierarchical_bootstrap.json"
SEEDS = (11, 21, 42)
SETS = {
    "repair_v1": ["models/multiseed/repair-paired-v1/multitask"],
    "repair_v2": ["models/multiseed/repair-paired-v2/multitask"],
    "matched_mt": ["models/multiseed/matched-fresh/multitask"],
    "matched_st": ["models/multiseed/matched-fresh/single-task-sentiment", "models/multiseed/matched-fresh/single-task-authenticity"],
    "mbert_v1": ["models/multiseed/mbert-v1/multitask"],
    "mdeberta_v1": ["models/multiseed/mdeberta-v1/multitask"],
}
DETERMINISTIC = ("tfidf_v1", "tfidf_v2")  # one fit each, broadcast against every seed
COMPARISONS = {
    "repair_xlmr_v2_minus_v1": ("repair_v2", "repair_v1", ["sentiment_perekrestok", "sentiment_wildberries", "sentiment_rureviews", "sentiment_ecommerce_pooled", "sentiment_maide_binary", "provenance_maide"]),
    "matched_mt_minus_st": ("matched_mt", "matched_st", ["sentiment_maide_binary", "provenance_maide"]),
    "encoder_mbert_minus_xlmr_v1": ("mbert_v1", "repair_v1", ["sentiment_ecommerce_pooled", "sentiment_maide_binary", "provenance_maide"]),
    "encoder_mdeberta_minus_xlmr_v1": ("mdeberta_v1", "repair_v1", ["sentiment_ecommerce_pooled", "sentiment_maide_binary", "provenance_maide"]),
    # secondary, unadjusted: retrained Transformers against the TF-IDF fitted on the same snapshot
    "xlmr_v1_minus_tfidf_v1": ("repair_v1", "tfidf_v1", ["sentiment_ecommerce_pooled", "provenance_maide"]),
    "xlmr_v2_minus_tfidf_v2": ("repair_v2", "tfidf_v2", ["sentiment_ecommerce_pooled", "provenance_maide"]),
    "mdeberta_v1_minus_tfidf_v1": ("mdeberta_v1", "tfidf_v1", ["sentiment_ecommerce_pooled", "provenance_maide"]),
}
REPLICATES = 2000


def task_of(view: str) -> str:
    return "authenticity" if view.startswith("provenance") else "sentiment"


def two_level(rows, a, b, view, rng):
    _, field, labels = TASK_VIEWS[view]
    idx = view_indices(rows, view)
    truth = np.array([rows[i][field] for i in idx])
    if len(b) == 1:  # deterministic baseline: pair it with every seed
        b = b * len(a)
    pa = [(np.array([x[i] for i in idx]), np.array([y[i] for i in idx])) for x, y in zip(a, b)]
    clusters = defaultdict(list)
    for k, i in enumerate(idx):
        clusters[cluster_of(rows[i], i)].append(k)
    groups = [np.array(v) for v in clusters.values()]

    def stat(sel, pairs):
        t = list(truth[sel])
        return float(np.mean([f1(t, list(pa[p][0][sel]), labels) - f1(t, list(pa[p][1][sel]), labels) for p in pairs]))

    observed = stat(np.arange(len(idx)), range(len(pa)))
    draws = []
    for _ in range(REPLICATES):
        pairs = rng.integers(0, len(pa), len(pa))
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(stat(np.concatenate([groups[j] for j in pick]), pairs))
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p_two = float(min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))
    return {"difference": observed, "ci95": [float(lo), float(hi)], "bootstrap_sign_p": p_two, "pairs": len(pa), "clusters": len(groups), "replicates": REPLICATES}


def main() -> int:
    rows = load_fresh()
    cache = json.loads(CACHE.read_text())
    systems = defaultdict(dict)
    for name, bases in SETS.items():
        for base in bases:
            for seed in SEEDS:
                for task, preds in cache[f"{base}/seed-{seed}"].items():
                    systems[name].setdefault(task, []).append(preds)
    for name in DETERMINISTIC:
        for task, preds in cache[name].items():
            systems[name][task] = [preds]
    rng = np.random.default_rng(20261130)
    out = {}
    for key, (a, b, views) in COMPARISONS.items():
        for view in views:
            t = task_of(view)
            out[f"{key}:{view}"] = two_level(rows, systems[a][t], systems[b][t], view, rng)
            c = out[f"{key}:{view}"]
            if b in DETERMINISTIC:  # record-only interval, same procedure as results.json
                c["record_only"] = paired_difference(rows, systems[a][t], systems[b][t], view, REPLICATES, 20260101)
            print(f"{key}:{view}  {c['difference']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]", flush=True)
    primary = [k for k in out if k.startswith(("repair_xlmr", "matched_mt")) and "pooled" not in k]
    for k, v in holm({k: out[k]["bootstrap_sign_p"] for k in primary}).items():
        out[k]["holm_p_primary_family"] = v
    OUT.write_text(json.dumps({
        "kind": "fresh_test_seed_and_record_bootstrap",
        "bootstrap": "two-level: seed pairs resampled with replacement, then test records (MAiDE-up: hotel clusters); percentile 95% CI",
        "cache_sha256": sha256_file(CACHE),
        "code_sha256": sha256_file(Path(__file__)),
        "primary_family": primary,
        "secondary_unadjusted": [k for k in out if "_minus_tfidf_" in k],
        "comparisons": out,
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
