"""Paired approximate randomization test for the primary fresh-test comparisons.

The bootstrap p values in results.json are tail shares of the bootstrap distribution of the
observed effect, which approximate but do not formally test a null hypothesis. This script
tests H0 "the two systems are exchangeable" directly: in each draw, for every seed pair and
every test cluster (e-commerce: record, MAiDE-up: hotel) the two systems' predictions are
swapped with probability 1/2, with one decision per cluster applied to all seed pairs (block permutation), and the seed-averaged Macro-F1 difference is recomputed.
p = (1 + #{|d*| >= |d_obs|}) / (1 + draws); Holm's correction over the seven primary tests.

Uses the cached predictions written by evaluate_fresh_test.py (no model inference).
Usage: PYTHONPATH=src .venv312/bin/python scripts/randomization_test_fresh.py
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
from evaluate_fresh_test import TASK_VIEWS, cluster_of, f1, holm, load_fresh, sha256_file, view_indices  # noqa: E402

CACHE = ROOT / "data/processed/fresh_test/predictions_cache.json"
OUT = ROOT / "reports/fresh-test/randomization_test.json"
SEEDS = (11, 21, 42)
DRAWS = 9999
SETS = {
    "repair_v1": ["models/multiseed/repair-paired-v1/multitask"],
    "repair_v2": ["models/multiseed/repair-paired-v2/multitask"],
    "matched_mt": ["models/multiseed/matched-fresh/multitask"],
    "matched_st": ["models/multiseed/matched-fresh/single-task-sentiment", "models/multiseed/matched-fresh/single-task-authenticity"],
}
PRIMARY = {
    "repair_xlmr_v2_minus_v1": ("repair_v2", "repair_v1", ["sentiment_perekrestok", "sentiment_wildberries", "sentiment_rureviews", "sentiment_maide_binary", "provenance_maide"]),
    "matched_mt_minus_st": ("matched_mt", "matched_st", ["sentiment_maide_binary", "provenance_maide"]),
}


def test(rows, a, b, view, rng):
    _, field, labels = TASK_VIEWS[view]
    code = {lab: j for j, lab in enumerate(labels)}
    k = len(labels)
    idx = view_indices(rows, view)

    def enc(seq):  # predictions outside the label set (e.g. neutral on binary views) count as errors
        return np.array([code.get(seq[i], k) for i in idx])

    truth = np.array([code[rows[i][field]] for i in idx])
    pairs = [(enc(x), enc(y)) for x, y in zip(a, b)]
    kk = k + 1  # extra column for out-of-set predictions

    def mf1(p):
        cm = np.bincount(truth * kk + p, minlength=kk * kk).reshape(kk, kk)[:k]
        tp = np.diag(cm[:, :k]).astype(float)
        denom = cm[:, :k].sum(0) + cm.sum(1)
        return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)))

    # sanity: the fast scorer agrees with the reference scorer
    t_lab = [rows[i][field] for i in idx]
    ref = np.mean([f1(t_lab, [a[s][i] for i in idx], labels) - f1(t_lab, [b[s][i] for i in idx], labels) for s in range(len(a))])
    observed = float(np.mean([mf1(x) - mf1(y) for x, y in pairs]))
    assert abs(ref - observed) < 1e-9, (view, ref, observed)

    cl = defaultdict(list)
    for j, i in enumerate(idx):
        cl[cluster_of(rows[i], i)].append(j)
    member = np.empty(len(idx), dtype=int)
    for c, js in enumerate(cl.values()):
        member[js] = c
    n_cl = len(cl)
    extreme = 0
    for _ in range(DRAWS):
        diffs = []
        m = (rng.random(n_cl) < 0.5)[member]  # one swap decision per cluster, shared by all seed pairs
        for x, y in pairs:
            diffs.append(mf1(np.where(m, y, x)) - mf1(np.where(m, x, y)))
        if abs(np.mean(diffs)) >= abs(observed) - 1e-12:
            extreme += 1
    return {"difference": observed, "p_randomization": (extreme + 1) / (DRAWS + 1), "draws": DRAWS, "clusters": n_cl, "pairs": len(pairs)}


def main() -> int:
    rows = load_fresh()
    cache = json.loads(CACHE.read_text())
    systems = defaultdict(dict)
    for name, bases in SETS.items():
        for base in bases:
            for seed in SEEDS:
                for task, preds in cache[f"{base}/seed-{seed}"].items():
                    systems[name].setdefault(task, []).append(preds)
    rng = np.random.default_rng(20261201)
    out = {}
    for key, (a, b, views) in PRIMARY.items():
        for view in views:
            t = "authenticity" if view.startswith("provenance") else "sentiment"
            out[f"{key}:{view}"] = test(rows, systems[a][t], systems[b][t], view, rng)
            print(f"{key}:{view} {out[f'{key}:{view}']['difference']:+.3f} p={out[f'{key}:{view}']['p_randomization']:.4f}", flush=True)
    for k, v in holm({k: v["p_randomization"] for k, v in out.items()}).items():
        out[k]["holm_p"] = v
    OUT.write_text(json.dumps({
        "kind": "fresh_test_paired_approximate_randomization",
        "null": "systems exchangeable: per test cluster (record; MAiDE-up hotel) predictions swapped with probability 1/2, one decision shared by all seed pairs",
        "p_value": "(1 + #{|d*| >= |d_obs|}) / (1 + draws), two-sided; Holm over the seven primary comparisons",
        "cache_sha256": sha256_file(CACHE),
        "code_sha256": sha256_file(Path(__file__)),
        "comparisons": out,
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
