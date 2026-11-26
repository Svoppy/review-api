"""Verify saved article metrics and emit a text-free manuscript evidence audit.

This script does not run inference, train models, or modify the benchmark.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [11, 21, 42, 84, 126]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    corpus_path = ROOT / "data/processed/joint_reviews.article30k.jsonl"
    raw = corpus_path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    summary = read_json(ROOT / "reports/multiseed/article30k-m2pro-retry1/summary.json")
    manifest = read_json(ROOT / "reports/multiseed/article30k-m2pro-retry1/release_manifest.json")
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == manifest["input"]["sha256"]
    source_counts = {}
    for source in sorted({r["source"] for r in records}):
        subset = [r for r in records if r["source"] == source]
        source_counts[source] = {
            "n": len(subset),
            "sentiment": dict(Counter(r["sentiment_label"] for r in subset)),
            "provenance": dict(Counter(r["authenticity_label"] for r in subset)),
        }
    maide = [r for r in records if r["source"] == "maide_up"]
    subtype = Counter((r["authenticity_label"], r.get("metadata", {}).get("authenticity_subtype")) for r in maide)
    slices = defaultdict(list)
    runs = []
    root = ROOT / "models/multiseed/article30k-m2pro"
    for family in ("baseline", "single-task-sentiment", "single-task-authenticity", "multitask"):
        for seed in SEEDS:
            report_path = root / family / f"seed-{seed}" / "train_report.json"
            report = read_json(report_path)
            assert report["input_sha256"] == digest
            for task, metrics in report["test_metrics"].items():
                if not metrics:
                    continue
                cm = metrics["confusion_matrix"]
                supports = [sum(row) for row in cm]
                n = sum(supports)
                accuracy = sum(cm[i][i] for i in range(len(cm))) / n
                f1 = mean(
                    2 * cm[i][i] / (supports[i] + sum(row[i] for row in cm))
                    if supports[i] + sum(row[i] for row in cm) else 0
                    for i in range(len(cm))
                )
                assert abs(accuracy - metrics["accuracy"]) < 1e-12
                assert abs(f1 - metrics["macro_f1"]) < 1e-12
            runs.append({"family": family, "seed": seed, "report": str(report_path.relative_to(ROOT)), "metrics_recomputed_from_confusion_matrix": True})
            if family == "multitask":
                for task, fields in report["robustness"].items():
                    for field in ("source", "domain", "language"):
                        for item in fields[field]["slices"]:
                            slices[(task, field, item["slice_value"])].append(item)
    slice_rows = []
    for (task, field, value), items in sorted(slices.items()):
        assert len(items) == len(SEEDS)
        assert len({item["support"] for item in items}) == 1
        slice_rows.append({
            "task": task, "field": field, "value": value,
            "support": items[0]["support"], "per_label_support": items[0]["per_label_support"],
            "macro_f1_mean": mean(item["macro_f1"] for item in items),
            "macro_f1_sample_sd": stdev(item["macro_f1"] for item in items),
        })
    seed42 = read_json(root / "multitask/seed-42/train_report.json")
    output = {
        "kind": "manuscript_evidence_audit", "training_or_inference_run": False,
        "input_sha256": digest, "records": len(records), "seeds": SEEDS,
        "source_counts": source_counts,
        "maide_label_subtype_counts": [{"label": k[0], "subtype": k[1], "n": v} for k, v in sorted(subtype.items())],
        "checked_runs": runs, "multitask_fixed_identity_slices": slice_rows,
        "seed42_test_metrics": seed42["test_metrics"],
        "aggregate_macro_f1": {family: {task: values["macro_f1"] for task, values in data["test_metrics"].items()} for family, data in summary["aggregates"].items()},
        "not_independently_recomputed": ["paired bootstrap intervals", "randomization p-values", "historical dirty training source snapshot"],
    }
    destination = ROOT / "reports/manuscript_review_20261016/evidence.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"Verified {len(runs)} saved runs; evidence: {destination}")
    print(json.dumps(source_counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
