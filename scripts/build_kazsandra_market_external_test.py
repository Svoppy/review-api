"""Freeze a ReviewGuard-external test from the official KazSAnDRA Market export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from external_sentiment_test_support import LABELS, load_reference, normalized, screen_containment
from reviewguard.data import map_rating_to_sentiment


ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "kazsandra_market"
UPSTREAM_REVISION = "d769cf7f7bd62b59f88915508d4bc062310b54d6"
SOURCE_URL = f"https://raw.githubusercontent.com/IS2AI/KazSAnDRA/{UPSTREAM_REVISION}/dataset"
ARCHIVES = {
    "06_sc_train_ib": "70ff171a8d600c6ce89597cb68b968fb1d500a350a3c84a92879c6a0a0fabd5e",
    "09_sc_valid": "06031177d1423d4bb44a459e5bf051aa6daac222fa80f022dd6f2a929a362005",
    "10_sc_test": "f1456fdda61257b5dc5eb26d86b39273e627fa30cd7b1bb63f5f9795dd34f57e",
}
CSV_FIELDS = ["custom_id", "text", "text_cleaned", "label", "domain"]
SEED = 42
PER_CLASS = 500
BALANCED_SIZE = 1500
EXPANDED_SIZE = 7500
TRIPLE_EXPANDED_SIZE = 22500
BALANCED_TEST_SHA256 = "7c6e8bcb0be603c911a0f3689cbbb117060e51f2da190cf814397b86f25dc81e"
EXPANDED_TEST_SHA256 = "ff90ff0677b7bdad940ca6263e13ba757bd847120dc29a1152374e24b6e8de3a"
EXCLUSION_REASONS = (
    "blank_rows",
    "exact_normalized_reference_rows",
    "conflicting_label_duplicate_rows",
    "same_label_duplicate_rows",
    "reference_containment_texts",
)
KAZAKH_CYRILLIC = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)
CYRILLIC = re.compile(r"[\u0400-\u04ff]")
IDENTIFIER_PREFIX = re.compile(r"^[a-zA-Z]+")


@dataclass(frozen=True)
class Review:
    identifier: str
    text: str
    rating: int
    label: str
    archive: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_market(source_dir: Path) -> tuple[list[Review], dict[str, dict]]:
    reviews: list[Review] = []
    archive_audits: dict[str, dict] = {}
    seen_ids: set[str] = set()
    for stem, expected_hash in ARCHIVES.items():
        path = source_dir / f"{stem}.zip"
        digest = sha256_file(path)
        if digest != expected_hash:
            raise ValueError(f"Unexpected SHA-256 for the pinned archive {path.name}")
        member = f"{stem}.csv"
        rating_counts: Counter[int] = Counter()
        source_rows = 0
        with ZipFile(path) as archive:
            if archive.namelist() != [member]:
                raise ValueError(f"Unexpected ZIP contents in {path.name}")
            with archive.open(member) as stream:
                rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))
                if rows.fieldnames != CSV_FIELDS:
                    raise ValueError(f"Unexpected CSV fields in {member}")
                for row in rows:
                    source_rows += 1
                    if row["domain"] != "market":
                        continue
                    identifier = row["custom_id"]
                    if not identifier or identifier in seen_ids:
                        raise ValueError(f"Market review IDs must be nonempty and unique in {member}")
                    seen_ids.add(identifier)
                    if row["label"] not in {"0", "1", "2", "3", "4"}:
                        raise ValueError(f"Unexpected encoded rating in {member}")
                    rating = int(row["label"]) + 1
                    rating_counts[rating] += 1
                    reviews.append(
                        Review(identifier, row["text"], rating, map_rating_to_sentiment(rating), stem)
                    )
        archive_audits[stem] = {
            "url": f"{SOURCE_URL}/{path.name}",
            "sha256": digest,
            "csv_member": member,
            "unfiltered_csv_rows": source_rows,
            "market_rating_support": dict(rating_counts),
        }
    return reviews, archive_audits


def orthography(text: str) -> str:
    if KAZAKH_CYRILLIC.search(text):
        return "kazakh_specific_cyrillic_present"
    if CYRILLIC.search(text):
        return "other_cyrillic_present"
    return "no_cyrillic"


def prefix_counts(reviews: list[Review]) -> dict[str, int]:
    prefixes: Counter[str] = Counter()
    for review in reviews:
        prefix = IDENTIFIER_PREFIX.match(review.identifier)
        prefixes[prefix.group(0).lower() if prefix else "no_alphabetic_prefix"] += 1
    return dict(prefixes)


def frozen_test_bytes(reviews: list[Review]) -> bytes:
    records = [
        {
            "record_id": hashlib.sha256(
                f"{DATASET_ID}:{UPSTREAM_REVISION}:{review.identifier}".encode("utf-8")
            ).hexdigest(),
            "text": review.text,
            "sentiment_label": review.label,
            "rating": review.rating,
            "group_id": None,
            "source": DATASET_ID,
            "domain": "ecommerce",
        }
        for review in reviews
    ]
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
    ).encode("utf-8")


def build_test(
    source_dir: Path, output: Path, manifest_path: Path, *, size: int = BALANCED_SIZE
) -> None:
    if size not in {BALANCED_SIZE, EXPANDED_SIZE, TRIPLE_EXPANDED_SIZE}:
        raise ValueError(f"Unsupported KazSAnDRA test size: {size}")
    reviews, archive_audits = read_market(source_dir)
    reference, reference_hashes = load_reference(ROOT)
    rows_by_text: dict[str, list[Review]] = defaultdict(list)
    exclusions: Counter[str] = Counter()
    for review in reviews:
        key = normalized(review.text)
        if not key:
            exclusions["blank_rows"] += 1
        elif key in reference:
            exclusions["exact_normalized_reference_rows"] += 1
        else:
            rows_by_text[key].append(review)

    eligible: dict[str, Review] = {}
    for key, matching in rows_by_text.items():
        if len({review.label for review in matching}) > 1:
            exclusions["conflicting_label_duplicate_rows"] += len(matching)
            continue
        exclusions["same_label_duplicate_rows"] += len(matching) - 1
        eligible[key] = min(matching, key=lambda review: review.identifier)

    contained = screen_containment(set(eligible), reference)
    exclusions["reference_containment_texts"] = len(contained)
    candidates_by_class: dict[str, list[Review]] = {label: [] for label in LABELS}
    for key, review in eligible.items():
        if key not in contained:
            candidates_by_class[review.label].append(review)

    candidate_support = {label: len(candidates_by_class[label]) for label in LABELS}
    if min(candidate_support.values()) < PER_CLASS:
        raise ValueError(f"Fewer than {PER_CLASS} eligible reviews per class: {candidate_support}")
    for candidates in candidates_by_class.values():
        candidates.sort(key=lambda review: review.identifier)
    rng = random.Random(SEED)
    selection: list[Review] = []
    for label in LABELS:
        selection.extend(rng.sample(candidates_by_class[label], PER_CLASS))
    rng.shuffle(selection)
    added: list[Review] = []
    if size >= EXPANDED_SIZE:
        if hashlib.sha256(frozen_test_bytes(selection)).hexdigest() != BALANCED_TEST_SHA256:
            raise RuntimeError("The reconstructed test differs from the original frozen 1,500 reviews")
        selected_ids = {review.identifier for review in selection}
        for label in ("negative", "neutral"):
            added.extend(
                review for review in candidates_by_class[label] if review.identifier not in selected_ids
            )
        remaining_positives = [
            review for review in candidates_by_class["positive"] if review.identifier not in selected_ids
        ]
        additional_positives = EXPANDED_SIZE - len(selection) - len(added)
        if not 0 <= additional_positives <= len(remaining_positives):
            raise ValueError(f"Cannot expand to {size} reviews with eligible support {candidate_support}")
        expansion_rng = random.Random(SEED)
        added.extend(expansion_rng.sample(remaining_positives, additional_positives))
        expansion_rng.shuffle(added)
        selection.extend(added)
        if hashlib.sha256(frozen_test_bytes(selection)).hexdigest() != EXPANDED_TEST_SHA256:
            raise RuntimeError("The reconstructed test differs from the frozen 7,500-review test")
        if size == TRIPLE_EXPANDED_SIZE:
            selected_ids = {review.identifier for review in selection}
            remaining_positives = [
                review for review in candidates_by_class["positive"] if review.identifier not in selected_ids
            ]
            extra_count = size - len(selection)
            if extra_count > len(remaining_positives):
                raise ValueError(f"Cannot expand to {size} reviews with eligible support {candidate_support}")
            extra_rng = random.Random(SEED + 1)
            extra = extra_rng.sample(remaining_positives, extra_count)
            extra_rng.shuffle(extra)
            added.extend(extra)
            selection.extend(extra)
    selected_normalized = {normalized(review.text) for review in selection}
    if (
        len(selected_normalized) != size
        or len(selection) != size
        or selected_normalized & reference
        or selected_normalized & contained
    ):
        raise RuntimeError("Frozen test failed its uniqueness or overlap check")

    test_bytes = frozen_test_bytes(selection)
    if sum(exclusions.values()) + sum(candidate_support.values()) != len(reviews):
        raise RuntimeError("Candidate and exclusion counts do not account for the source pool")
    manifest = {
        "dataset_id": DATASET_ID,
        "test_sha256": hashlib.sha256(test_bytes).hexdigest(),
        "test_rows": len(selection),
        "class_support": dict(Counter(review.label for review in selection)),
        "reference_file_sha256": reference_hashes,
        "selection_seed": SEED,
        "label_basis": "original review stars, recovered as encoded score-classification label + 1",
        "rating_mapping": {"1-2": "negative", "3": "neutral", "4-5": "positive"},
        "group_kind": None,
        "upstream": {
            "repository": "https://github.com/IS2AI/KazSAnDRA",
            "paper": "https://aclanthology.org/2024.lrec-main.844/",
            "revision": UPSTREAM_REVISION,
            "license": "CC-BY-4.0 per the authors' LREC-COLING 2024 paper",
            "collection_period_reported_by_authors": "September 2022 to September 2023",
            "domain": "Market reviews manually collected from online marketplaces by the publisher",
            "marketplace_names": "not disclosed in the publisher's paper or CSV metadata",
            "archives": archive_audits,
        },
        "market_export_rows": len(reviews),
        "market_export_class_support": dict(Counter(review.label for review in reviews)),
        "market_export_id_prefix_support": prefix_counts(reviews),
        "test_id_prefix_support": prefix_counts(selection),
        "id_prefix_semantics": "The publisher supplies these custom_id prefixes without documenting their provider or product identity.",
        "source_export_note": "Available Market rows across original imbalanced score-classification archives; the paper's 30,289/913 raw Market and three-star counts precede this export.",
        "acquisition_protocol": "Pool the publisher's original imbalanced score classification train, validation and test archives for a new ReviewGuard-external test. Keep the original text.",
        "selection_protocol": "Sample 500 unique casefolded whitespace-normalized texts per label from the screened candidate pool using Python Random(seed) over records sorted by publisher review ID. Shuffle the combined test with the same generator.",
        "comparison_scope": "Transfer to a separately published item-review dataset with rating-derived target labels. The release provides review-level identifiers.",
        "selected_archive_support": dict(Counter(review.archive for review in selection)),
        "eligible_class_support": candidate_support,
        "exclusions_before_sampling": {reason: exclusions[reason] for reason in EXCLUSION_REASONS},
        "cross_corpus_overlap": {
            "reference_unique_normalized_texts": len(reference),
            "exact_normalized_selected_matches": 0,
            "screened_containment_selected_matches": 0,
            "containment_rule": "Whole candidate occurs in prior text, or whole prior text occurs in candidate and has at least eight tokens and at least 80% of the candidate's token count.",
            "normalization": "Casefold and collapse whitespace for overlap screening. Keep the publisher's original text in the frozen records.",
        },
        "language_audit": {
            "row_language_available": False,
            "upstream_note": "The authors describe a Kazakh-oriented collection with Kazakh–Russian code-switching and Cyrillic/Latin orthography variation.",
            "orthography_note": "Disjoint categories based on character presence. The audit describes orthography.",
            "orthography_counts_market_export": dict(Counter(orthography(review.text) for review in reviews)),
            "orthography_counts_test": dict(Counter(orthography(review.text) for review in selection)),
        },
    }
    if size >= EXPANDED_SIZE:
        manifest["selection_protocol"] = (
            "Preserve the original 1,500 frozen rows in order. Append all remaining eligible negative and "
            "neutral reviews. Use a new Python Random(seed) generator to sample the remaining positive "
            "reviews from records sorted by publisher review ID and shuffle only the appended rows."
        )
        if size == EXPANDED_SIZE:
            manifest["expansion"] = {
                "original_test_sha256": BALANCED_TEST_SHA256,
                "original_test_rows": BALANCED_SIZE,
                "original_rows_preserved_as_byte_prefix": BALANCED_SIZE,
                "added_rows": len(added),
                "added_class_support": dict(Counter(review.label for review in added)),
            }
        else:
            manifest["selection_protocol"] = (
                "Preserve the frozen 7,500-review test byte-for-byte, which already includes every eligible negative and neutral review; append 15,000 distinct positive reviews sampled from the remaining screened pool with seed 43."
            )
            manifest["expansion"] = {
                "original_test_sha256": EXPANDED_TEST_SHA256,
                "original_test_rows": EXPANDED_SIZE,
                "original_rows_preserved_as_byte_prefix": EXPANDED_SIZE,
                "added_rows": len(added) - (EXPANDED_SIZE - BALANCED_SIZE),
                "added_class_support": {"negative": 0, "neutral": 0, "positive": size - EXPANDED_SIZE},
                "minority_class_limit": "All eligible negative and neutral reviews in the pinned Market export were already present in the 7,500-review test; they cannot be increased without adding another source.",
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(test_bytes)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/raw/kazsandra")
    parser.add_argument("--size", type=int, choices=(BALANCED_SIZE, EXPANDED_SIZE, TRIPLE_EXPANDED_SIZE), default=BALANCED_SIZE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    output_suffix = "_22500" if args.size == TRIPLE_EXPANDED_SIZE else "_7500" if args.size == EXPANDED_SIZE else ""
    output = args.output or ROOT / f"data/processed/external_tests/kazsandra_market_test{output_suffix}.jsonl"
    manifest = args.manifest or ROOT / f"reports/external-tests/kazsandra_market{output_suffix}_manifest.json"
    if output.resolve() == manifest.resolve():
        parser.error("--output and --manifest must be different files")
    build_test(args.source_dir, output, manifest, size=args.size)


if __name__ == "__main__":
    main()
