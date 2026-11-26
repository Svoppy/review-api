"""Compare the two ReviewGuard corpus versions on frozen external tests."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn
from sklearn.metrics import classification_report
from threadpoolctl import threadpool_limits

from audit_rureviews_repair_sensitivity import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    LEGACY_SNAPSHOT,
    REPAIRED_SNAPSHOT,
    ROOT,
    bootstrap,
    load_jsonl,
    sha256_file,
)
from external_sentiment_test_support import LABELS, load_reference, normalized, screen_containment
from reviewguard.training.baseline import BaselineConfig, ClassicalBaselineTrainer
from reviewguard.training.metrics import compute_classification_metrics

DATA = Path("data/processed/external_tests")
REPORTS = Path("reports/external-tests")
DATASETS = ("yandex_geo", "kazsandra_market")
CORPORA = {"v1": LEGACY_SNAPSHOT, "v2": REPAIRED_SNAPSHOT}
BASE_TEST_SIZE = 1_500
EXPANDED_TEST_SIZE = 7_500
TRIPLE_EXPANDED_TEST_SIZE = 22_500


def load_test(
    dataset_id: str,
    reference_hashes: dict[str, str],
    test_size: int = BASE_TEST_SIZE,
) -> tuple[list[dict], dict]:
    suffix = f"_{test_size}" if test_size != BASE_TEST_SIZE else ""
    test_path = DATA / f"{dataset_id}_test{suffix}.jsonl"
    manifest_path = REPORTS / f"{dataset_id}{suffix}_manifest.json"
    manifest = json.loads((ROOT / manifest_path).read_text(encoding="utf-8"))
    if manifest["dataset_id"] != dataset_id or manifest["test_sha256"] != sha256_file(test_path):
        raise ValueError(f"Frozen test checksum or name does not match: {test_path}")
    if manifest["reference_file_sha256"] != reference_hashes:
        raise ValueError(f"Screening inputs changed since test preparation: {manifest_path}")

    records = load_jsonl(test_path)
    class_support = Counter(row["sentiment_label"] for row in records)
    balanced = len(set(class_support.values())) == 1
    requires_balance = test_size == BASE_TEST_SIZE or dataset_id == "yandex_geo"
    if (
        len(records) != test_size
        or manifest["test_rows"] != len(records)
        or manifest["class_support"] != dict(class_support)
        or set(class_support) != set(LABELS)
        or (requires_balance and not balanced)
    ):
        raise ValueError(f"Unexpected class support in {test_path}")

    record_ids = {row["record_id"] for row in records}
    texts = {normalized(row["text"]) for row in records}
    if not all(record_ids) or "" in texts or len(record_ids) != len(records) or len(texts) != len(records):
        raise ValueError(f"Empty or repeated row identifiers or normalized text in {test_path}")

    for row in records:
        rating = row["rating"]
        if rating not in range(1, 6) or isinstance(rating, bool):
            raise ValueError(f"Invalid review rating in {test_path}")
        expected = LABELS[0 if rating <= 2 else 1 if rating == 3 else 2]
        if row["sentiment_label"] != expected:
            raise ValueError(f"Rating-to-label mapping differs in {test_path}")

    groups = {row["group_id"] for row in records}
    if manifest["group_kind"] and (None in groups or "" in groups or len(groups) != len(records)):
        raise ValueError(f"Expected one review per known group in {test_path}")
    if not manifest["group_kind"] and groups != {None}:
        raise ValueError(f"Unexpected group IDs in {test_path} without group documentation")

    summary = {
        "test_input": test_path.as_posix(),
        "test_manifest": manifest_path.as_posix(),
        "test_manifest_sha256": sha256_file(manifest_path),
        "test_sha256": manifest["test_sha256"],
        "test_rows": len(records),
        "class_support": dict(class_support),
        "balanced_classes": balanced,
        "selection_seed": manifest["selection_seed"],
        "label_basis": manifest["label_basis"],
        "group_kind": manifest["group_kind"],
        "distinct_groups": len(groups) if manifest["group_kind"] else None,
    }
    if test_size in {EXPANDED_TEST_SIZE, TRIPLE_EXPANDED_TEST_SIZE}:
        previous_size = BASE_TEST_SIZE if test_size == EXPANDED_TEST_SIZE else EXPANDED_TEST_SIZE
        previous_records, previous = load_test(dataset_id, reference_hashes, previous_size)
        expanded_by_id = {row["record_id"]: row for row in records}
        if any(expanded_by_id.get(row["record_id"]) != row for row in previous_records):
            raise ValueError(f"The expanded test does not preserve every previous row: {test_path}")
        summary["expansion"] = {
            "previous_test_input": previous["test_input"],
            "previous_test_sha256": previous["test_sha256"],
            "preserved_previous_rows": len(previous_records),
            "added_rows": len(records) - len(previous_records),
            "added_class_support": {
                label: class_support[label] - previous["class_support"][label] for label in LABELS
            },
        }
    return records, summary


def evaluate(test_size: int = BASE_TEST_SIZE) -> dict:
    reference_texts, reference_hashes = load_reference(ROOT)
    tests = {dataset_id: load_test(dataset_id, reference_hashes, test_size) for dataset_id in DATASETS}
    test_texts = {
        dataset_id: {normalized(row["text"]) for row in records}
        for dataset_id, (records, _) in tests.items()
    }
    combined = set.union(*test_texts.values())
    if combined & reference_texts or screen_containment(combined, reference_texts):
        raise ValueError("At least one frozen test text matches the historical reference pools")
    del reference_texts

    config = BaselineConfig()
    output = {
        "analysis": "external_rating_based_sentiment_sensitivity",
        "test_size_per_dataset": test_size,
        "scope": (
            "Two identical TF-IDF plus logistic regression training procedures fitted to the complete "
            "original and repaired snapshots. Each is evaluated on the same frozen test within each "
            "dataset at its recorded class mix. The comparison changes parsing and quota sampling "
            "together. Ratings define the target; estimates are conditional on these tests and two "
            "fitted models."
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "thread_limit": 1,
        },
        "baseline_config": asdict(config),
        "sentiment_labels_order": list(LABELS),
        "training": {},
        "screening": {
            "reference_file_sha256": reference_hashes,
            "test_exact_normalized_overlap_with_reference": 0,
            "test_containment_matches_with_reference": 0,
            "cross_dataset_exact_normalized_overlap": len(set.intersection(*test_texts.values())),
        },
        "datasets": {},
        "code_sha256": {
            str(path): sha256_file(path)
            for path in (
                Path("scripts/evaluate_external_sentiment_tests.py"),
                Path("scripts/external_sentiment_test_support.py"),
                Path("scripts/audit_rureviews_repair_sensitivity.py"),
                Path("src/reviewguard/training/baseline.py"),
                Path("src/reviewguard/training/metrics.py"),
            )
        },
    }
    predictions: dict[str, dict[str, list[str]]] = {}
    text_without_features: dict[str, dict[str, int]] = {}
    for version, path in CORPORA.items():
        records = [
            {"text": row["text"], "sentiment_label": row["sentiment_label"]}
            for row in load_jsonl(path)
        ]
        support = Counter(row["sentiment_label"] for row in records)
        if len(records) != 30_000 or set(support) != set(LABELS):
            raise ValueError(f"Unexpected corpus size or labels: {path}")
        output["training"][version] = {
            "input": path.as_posix(),
            "sha256": reference_hashes[path.as_posix()],
            "records": len(records),
            "class_support": dict(support),
        }
        with threadpool_limits(limits=1):
            trainer = ClassicalBaselineTrainer(config).fit(records)
            for dataset_id, (test_records, _) in tests.items():
                labels = trainer.predict(test_records)["sentiment"]
                if labels is None:
                    raise ValueError(f"Baseline did not predict sentiment for {dataset_id}")
                predictions.setdefault(dataset_id, {})[version] = labels
                features = trainer.models["sentiment"].named_steps["tfidf"].transform(
                    [row["text"] for row in test_records]
                )
                text_without_features.setdefault(dataset_id, {})[version] = int(
                    np.count_nonzero(features.getnnz(axis=1) == 0)
                )

    for dataset_id, (test_records, manifest_summary) in tests.items():
        truth = [row["sentiment_label"] for row in test_records]
        labels_by_version = predictions[dataset_id]
        scores = {}
        for version, predicted in labels_by_version.items():
            score = compute_classification_metrics(truth, predicted, labels=list(LABELS)).to_dict()
            per_class = classification_report(
                truth, predicted, labels=list(LABELS), output_dict=True, zero_division=0
            )
            score["per_class"] = {label: per_class[label] for label in LABELS}
            score["test_texts_without_tfidf_features"] = text_without_features[dataset_id][version]
            scores[version] = score
        by_label = {label: index for index, label in enumerate(LABELS)}
        intervals = bootstrap(
            np.asarray([by_label[label] for label in truth]),
            np.asarray([by_label[label] for label in labels_by_version["v1"]]),
            np.asarray([by_label[label] for label in labels_by_version["v2"]]),
        )
        intervals["macro_f1"]["estimate"] = scores["v2"]["macro_f1"] - scores["v1"]["macro_f1"]
        intervals["neutral_recall"]["estimate"] = (
            scores["v2"]["per_class"]["neutral"]["recall"]
            - scores["v1"]["per_class"]["neutral"]["recall"]
        )
        output["datasets"][dataset_id] = {
            **manifest_summary,
            "metrics": scores,
            "paired_bootstrap": {
                "comparison": "v2_minus_v1",
                "resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "interval": "95% paired percentile interval, stratified by true class",
                "resampling_unit": manifest_summary["group_kind"] or "unique_normalized_text",
                "metrics": intervals,
            },
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-size", type=int, choices=(BASE_TEST_SIZE, EXPANDED_TEST_SIZE, TRIPLE_EXPANDED_TEST_SIZE), default=BASE_TEST_SIZE
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suffix = f"_{args.test_size}" if args.test_size != BASE_TEST_SIZE else ""
    output = args.output or ROOT / REPORTS / f"tfidf_comparison{suffix}.json"
    report = evaluate(args.test_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
