"""Compare TF-IDF sentiment on two snapshots using one screened RuReviews test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
import scipy
import sklearn
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from reviewguard.data.pipeline import normalize_sentiment_label, normalize_text
from reviewguard.training.baseline import BaselineConfig, ClassicalBaselineTrainer


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data/processed")
RAW = Path("data/raw/rureviews/women-clothing-accessories.3-class.balanced.csv")
LEGACY_EXPORT = DATA / "rureviews.jsonl"
REPAIRED_EXPORT = DATA / "rureviews.v2.jsonl"
LEGACY_SNAPSHOT = DATA / "joint_reviews.article30k.jsonl"
REPAIRED_SNAPSHOT = DATA / "joint_reviews.article30k.v2.jsonl"
LEGACY_LOADER_COMMIT = "64cf0a580d4a28434454aba763bec51ff052c689"
HISTORY_POOLS = tuple(
    DATA / name
    for name in (
        "joint_reviews.article30k.jsonl",
        "joint_reviews.pilot1k.jsonl",
        "joint_reviews.pilot.jsonl",
        "joint_reviews.balanced6k.jsonl",
        "joint_reviews.article20k.jsonl",
        "joint_reviews.article80k.candidate.jsonl",
        "learning_curves/joint_reviews.article20k.500.jsonl",
        "learning_curves/joint_reviews.article20k.1000.jsonl",
        "learning_curves/joint_reviews.article20k.2000.jsonl",
        "learning_curves/joint_reviews.article20k.5000.jsonl",
    )
)
CURRENT_POOLS = (REPAIRED_SNAPSHOT, DATA / "joint_reviews.article30k.v2.matched-both-labels.jsonl")
LABELS = ("negative", "neutral", "positive")
PER_CLASS = 300
TEST_SEED = 42
BOOTSTRAP_SEED = 20261125
BOOTSTRAP_RESAMPLES = 2_000


@dataclass(frozen=True)
class RawReview:
    ordinal: int
    first_line: int
    last_line: int
    text: str
    label: str


def sha256_file(path: Path) -> str:
    with (ROOT / path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with (ROOT / path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def legacy_spans(
    stored: dict[str, dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    """Replay the accepted-record ordinals of the original line-buffer parser."""
    spans = {}
    buffer = ""
    with (ROOT / RAW).open(encoding="utf-8") as stream:
        if stream.readline().strip() != "review\tsentiment":
            raise ValueError("Unexpected legacy source header")
        first_line = 2
        for last_line, line in enumerate(stream, start=2):
            if not line.strip() and not buffer:
                first_line = last_line + 1
                continue
            buffer += line
            candidate = buffer.rstrip("\n")
            if "\t" not in candidate:
                continue
            text, raw_label = candidate.rsplit("\t", 1)
            if raw_label.strip().lower() == "neautral":
                continue
            try:
                label = normalize_sentiment_label(raw_label)
            except ValueError:
                continue
            if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
                text = text[1:-1].replace('""', '"')
            ordinal = str(len(spans) + 1)
            row = stored.get(ordinal)
            if row is None or (row["text"], row["sentiment_label"]) != (normalize_text(text), label):
                raise ValueError(f"Legacy parser replay differs at accepted row {ordinal}")
            spans[ordinal] = first_line, last_line
            first_line = last_line + 1
            buffer = ""
    if spans.keys() != stored.keys():
        raise ValueError("Legacy parser replay and stored ordinals differ")
    return spans


def read_raw_reviews() -> list[RawReview]:
    reviews = []
    with (ROOT / RAW).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        if next(reader) != ["review", "sentiment"]:
            raise ValueError("Unexpected corrected source header")
        ordinal = 0
        first_line = reader.line_num + 1
        for fields in reader:
            last_line = reader.line_num
            if fields:
                ordinal += 1
                text = normalize_text("\t".join(fields[:-1]))
                label = normalize_sentiment_label(fields[-1])
                if label not in LABELS:
                    raise ValueError(f"Unexpected label at raw ordinal {ordinal}")
                if text:
                    reviews.append(RawReview(ordinal, first_line, last_line, text, label))
            first_line = last_line + 1
    stored = load_jsonl(REPAIRED_EXPORT)
    replay = [(str(review.ordinal), review.text, review.label) for review in reviews]
    if replay != [(row["record_id"], row["text"], row["sentiment_label"]) for row in stored]:
        raise ValueError("Strict raw parser replay differs from the corrected export")
    return reviews


def contained_candidates(candidates: set[str], exposed_texts: set[str]) -> set[str]:
    """Match the entire candidate as a whitespace-token sequence in exposed texts."""
    by_prefix: dict[tuple[str, ...], list[tuple[str, list[str]]]] = defaultdict(list)
    for text in candidates:
        tokens = text.split()
        by_prefix[tuple(tokens[:3])].append((text, tokens))

    contained = set()
    for text in exposed_texts:
        tokens = text.split()
        for start in range(len(tokens)):
            for width in (1, 2, 3):
                prefix = tuple(tokens[start : start + width])
                if len(prefix) != width:
                    continue
                for candidate, full_tokens in by_prefix.get(prefix, ()):
                    if candidate not in contained and tokens[start : start + len(full_tokens)] == full_tokens:
                        contained.add(candidate)
    return contained


def choose_holdout() -> tuple[list[RawReview], dict[str, Any]]:
    stored_legacy = {row["record_id"]: row for row in load_jsonl(LEGACY_EXPORT)}
    spans = legacy_spans(stored_legacy)
    raw_reviews = read_raw_reviews()
    raw_by_ordinal = {str(review.ordinal): review for review in raw_reviews}

    exposed_texts = set()
    legacy_ids = set()
    repaired_ids = set()
    for path in HISTORY_POOLS + CURRENT_POOLS:
        for row in load_jsonl(path):
            exposed_texts.add(normalized(row["text"]))
            if row["source"] == "rureviews":
                ordinal = row["record_id"]
                if path in HISTORY_POOLS:
                    if row != stored_legacy[ordinal]:
                        raise ValueError(f"Legacy subset {path} does not match its source export")
                    legacy_ids.add(ordinal)
                else:
                    review = raw_by_ordinal[ordinal]
                    if (row["text"], row["sentiment_label"]) != (review.text, review.label):
                        raise ValueError(f"Corrected subset {path} does not match its source export")
                    repaired_ids.add(ordinal)

    occupied_lines = set()
    for ordinal in legacy_ids:
        first, last = spans[ordinal]
        occupied_lines.update(range(first, last + 1))
    span_exposed = {
        review.ordinal
        for review in raw_reviews
        if any(line in occupied_lines for line in range(review.first_line, review.last_line + 1))
    }
    exposed_ordinals = span_exposed | {int(ordinal) for ordinal in repaired_ids}
    exposed_texts.update(
        normalized(review.text) for review in raw_reviews if review.ordinal in exposed_ordinals
    )
    candidate_groups: dict[str, list[RawReview]] = defaultdict(list)
    for review in raw_reviews:
        text = normalized(review.text)
        if review.ordinal not in exposed_ordinals and text not in exposed_texts:
            candidate_groups[text].append(review)

    eligible = {}
    conflicts = 0
    for text, group in candidate_groups.items():
        if len({review.label for review in group}) == 1:
            eligible[text] = group[0]
        else:
            conflicts += 1
    contained = contained_candidates(set(eligible), exposed_texts)
    candidates_by_class = {
        label: [
            review
            for text, review in eligible.items()
            if review.label == label and text not in contained
        ]
        for label in LABELS
    }
    rng = Random(TEST_SEED)
    holdout = [
        review
        for label in LABELS
        for review in rng.sample(candidates_by_class[label], k=PER_CLASS)
    ]
    raw_digest = sha256_file(RAW)
    digest_items = [
        [review.label, sha256_text(f"{raw_digest}:{review.ordinal}"), sha256_text(normalized(review.text))]
        for review in holdout
    ]
    audit = {
        "raw_nonempty_rows": len(raw_reviews),
        "legacy_rows_replayed": len(spans),
        "legacy_pool_rureviews_ordinals": len(legacy_ids),
        "raw_rows_overlapping_legacy_spans": len(span_exposed),
        "corrected_pool_rureviews_ordinals": len(repaired_ids),
        "raw_rows_excluded_by_ordinal_union": len(exposed_ordinals),
        "exact_text_screened_groups": len(candidate_groups),
        "conflicting_label_groups_excluded": conflicts,
        "directly_contained_groups_excluded": len(contained),
        "eligible_unique_texts_per_class": {
            label: len(group) for label, group in candidates_by_class.items()
        },
        "selection_seed": TEST_SEED,
        "holdout_rows": len(holdout),
        "holdout_support": dict(Counter(review.label for review in holdout)),
        "holdout_identity_sha256": sha256_text(json.dumps(digest_items, separators=(",", ":"))),
    }
    return holdout, audit


def metrics(matrix: np.ndarray) -> dict[str, float]:
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    f1 = 2 * matrix.diagonal() / (support + predicted)
    return {
        "macro_f1": float(f1.mean()),
        "neutral_recall": float(matrix[1, 1] / support[1]),
        "neutral_f1": float(f1[1]),
    }


def bootstrap(
    truth: np.ndarray, legacy: np.ndarray, repaired: np.ndarray
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    class_indices = [np.flatnonzero(truth == index) for index in range(len(LABELS))]
    differences = {key: [] for key in ("macro_f1", "neutral_recall")}
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = np.concatenate([rng.choice(indices, size=len(indices)) for indices in class_indices])
        old = metrics(np.bincount(3 * truth[sample] + legacy[sample], minlength=9).reshape(3, 3))
        new = metrics(np.bincount(3 * truth[sample] + repaired[sample], minlength=9).reshape(3, 3))
        for key in differences:
            differences[key].append(new[key] - old[key])
    return {
        key: {"lower": float(np.quantile(values, 0.025)), "upper": float(np.quantile(values, 0.975))}
        for key, values in differences.items()
    }


def run() -> dict[str, Any]:
    # Freeze the same eligible rows and their identities before fitting either arm.
    holdout, selection_audit = choose_holdout()
    test_records = [{"text": review.text} for review in holdout]
    truth = np.asarray([LABELS.index(review.label) for review in holdout])
    config = BaselineConfig()
    results = {}
    predictions = {}
    for version, path in (("v1", LEGACY_SNAPSHOT), ("v2", REPAIRED_SNAPSHOT)):
        corpus = load_jsonl(path)
        if len(corpus) != 30_000 or any(row["sentiment_label"] not in LABELS for row in corpus):
            raise ValueError(f"Unexpected class or size for {version} corpus")
        records = [{"text": row["text"], "sentiment_label": row["sentiment_label"]} for row in corpus]
        with threadpool_limits(limits=1):
            trainer = ClassicalBaselineTrainer(config).fit(records)
            predicted = trainer.predict(test_records)["sentiment"]
        if predicted is None:
            raise ValueError(f"No sentiment predictions returned by the {version} arm")
        predictions[version] = np.asarray([LABELS.index(label) for label in predicted])
        matrix = confusion_matrix(truth, predictions[version], labels=range(len(LABELS)))
        results[version] = {
            "training_rows": len(corpus),
            "training_class_support": dict(Counter(row["sentiment_label"] for row in records)),
            "confusion_matrix": matrix.tolist(),
            **metrics(matrix),
        }
    intervals = bootstrap(truth, predictions["v1"], predictions["v2"])
    for key, interval in intervals.items():
        interval["estimate"] = results["v2"][key] - results["v1"][key]

    return {
        "analysis": "exploratory_same_release_rureviews_sentiment_sensitivity",
        "scope": (
            "Two deterministic TF-IDF/logistic-regression fits estimate the joint change from "
            "normalization and quota resampling under one balanced, screened same-release test. "
            "The test does not establish near-duplicate, entity, or external-source independence "
            "and the result does not estimate a Transformer effect."
        ),
        "workspace_history_cutoff": "2026-11-25",
        "legacy_loader_reference_commit": LEGACY_LOADER_COMMIT,
        "legacy_history_file_sha256": {str(path): sha256_file(path) for path in HISTORY_POOLS},
        "corrected_history_file_sha256": {str(path): sha256_file(path) for path in CURRENT_POOLS},
        "mapping_file_sha256": {
            str(path): sha256_file(path) for path in (RAW, LEGACY_EXPORT, REPAIRED_EXPORT)
        },
        "code_sha256": {
            str(path): sha256_file(path)
            for path in (
                Path(__file__).resolve().relative_to(ROOT),
                Path("src/reviewguard/data/pipeline.py"),
                Path("src/reviewguard/training/baseline.py"),
            )
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "thread_limit": 1,
        },
        "holdout": selection_audit,
        "sentiment_labels_order": LABELS,
        "baseline_config": asdict(config),
        "results": results,
        "paired_bootstrap": {
            "comparison": "v2_minus_v1",
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "interval": "95 percent percentile interval, resampling the same test texts for both arms within their true label",
            "metrics": intervals,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/audit/rureviews_repair_sensitivity.json",
        help="Path for an aggregate JSON report",
    )
    args = parser.parse_args()
    report = run()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
