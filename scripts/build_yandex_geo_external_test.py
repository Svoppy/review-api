"""Build a balanced, organization-disjoint Yandex Geo sentiment test.

The input reviews and output JSONL remain local; the manifest contains no text.
This is a rating-supervised transfer test, not authenticity ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path

from external_sentiment_test_support import LABELS, load_reference, normalized, screen_containment

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/yandex_geo_reviews.article80k_deduped.jsonl"
DEFAULT_OUTPUT = ROOT / "data/processed/external_tests/yandex_geo_test.jsonl"
DEFAULT_MANIFEST = ROOT / "reports/external-tests/yandex_geo_manifest.json"
SEED = 42
PER_CLASS = 500
RESERVE = 3000
PREVIOUS_EXPANDED = ROOT / "data/processed/external_tests/yandex_geo_test_7500.jsonl"
PREVIOUS_MANIFEST = ROOT / "reports/external-tests/yandex_geo_7500_manifest.json"
REVISION = "02366bc66bd43aa69e707747487ec8f3c22cac84"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rank(record_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{SEED}:{record_id}".encode()).digest(), "big")


def build(output: Path, manifest_path: Path, *, expanded: bool = False, triple_expanded: bool = False) -> None:
    if output.resolve() == manifest_path.resolve():
        raise ValueError("Output and manifest must differ")
    if (expanded or triple_expanded) and ({output.resolve(), manifest_path.resolve()} &
                     {DEFAULT_OUTPUT.resolve(), DEFAULT_MANIFEST.resolve()}):
        raise ValueError("Expanded build must not overwrite the original frozen artifacts")
    reference_texts, reference_hashes = load_reference(ROOT)
    per_class = 7500 if triple_expanded else 2500 if expanded else PER_CLASS
    reserve = 24000 if triple_expanded else 6000 if expanded else RESERVE
    original: list[dict] = []
    original_manifest = None
    if expanded or triple_expanded:
        original_manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
        if (original_manifest["test_sha256"] != sha256_file(DEFAULT_OUTPUT)
                or original_manifest["test_sha256"] != "856498c53f865c150a9b6374777b0a1fc29a7bdfea786af32b331d227f4cbe49"
                or original_manifest["reference_file_sha256"] != reference_hashes):
            raise ValueError("Frozen original test or reference inputs changed")
        original = [json.loads(line) for line in DEFAULT_OUTPUT.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(original) != 1500 or Counter(row["sentiment_label"] for row in original) != {label: 500 for label in LABELS}:
            raise ValueError("Unexpected original test size or class support")
    prior_expanded: list[dict] = []
    prior_manifest = None
    if triple_expanded:
        prior_manifest = json.loads(PREVIOUS_MANIFEST.read_text(encoding="utf-8"))
        if (prior_manifest["test_sha256"] != sha256_file(PREVIOUS_EXPANDED)
                or prior_manifest["test_rows"] != 7500
                or prior_manifest["reference_file_sha256"] != reference_hashes):
            raise ValueError("Frozen 7,500-review test or reference inputs changed")
        prior_expanded = [json.loads(line) for line in PREVIOUS_EXPANDED.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(prior_expanded) != 7500 or Counter(row["sentiment_label"] for row in prior_expanded) != {label: 2500 for label in LABELS}:
            raise ValueError("Unexpected frozen 7,500-review test size or class support")
    reserves: dict[str, list[tuple[int, str, dict]]] = {label: [] for label in LABELS}
    counts = Counter()
    ids: set[str] = set()
    with SOURCE.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            counts["source_rows"] += 1
            record_id = row.get("record_id")
            if not isinstance(record_id, str) or not record_id or record_id in ids:
                raise ValueError("Missing or duplicate source record ID")
            ids.add(record_id)
            label = row.get("sentiment_label")
            rating = row.get("rating")
            expected = ("negative" if rating in (1, 2) else "neutral" if rating == 3
                        else "positive" if rating in (4, 5) else None)
            text = row.get("text")
            group = row.get("product_id")
            if (label not in reserves or label != expected or row.get("language") != "ru"
                    or not isinstance(text, str) or not normalized(text)
                    or not isinstance(group, str) or not group.startswith("org_")):
                counts["invalid_or_ineligible_rows"] += 1
                continue
            norm = normalized(text)
            if norm in reference_texts:
                counts["exact_normalized_reference_matches"] += 1
                continue
            counts[f"eligible_{label}"] += 1
            priority = rank(record_id)
            # A max-heap via negative rank retains the lowest deterministic ranks.
            item = (-priority, record_id, row)
            heap = reserves[label]
            if len(heap) < reserve:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

    candidates = sorted(((-priority, record_id, row) for heap in reserves.values()
                         for priority, record_id, row in heap), key=lambda x: (x[0], x[1]))
    candidate_texts = {normalized(row["text"]) for _, _, row in candidates}
    contained = screen_containment(candidate_texts, reference_texts)
    selected: list[dict] = list(prior_expanded or original)
    selected_texts = {normalized(row["text"]) for row in selected}
    groups = {row["group_id"] for row in selected}
    selected_ids = {row["record_id"] for row in selected}
    support = Counter(row["sentiment_label"] for row in selected)
    if len(selected_texts) != len(selected) or len(groups) != len(selected) or len(selected_ids) != len(selected):
        raise ValueError("Original test rows are not unique")
    if selected_texts & reference_texts or screen_containment(selected_texts, reference_texts):
        raise ValueError("Original test failed reference screening")
    for _, record_id, row in candidates:
        label = row["sentiment_label"]
        text = normalized(row["text"])
        if text in contained:
            counts["reserve_containment_matches"] += 1
            continue
        if support[label] >= per_class:
            continue
        if record_id in selected_ids:
            continue
        if row["product_id"] in groups:
            counts["reserve_group_conflicts"] += 1
            continue
        if text in selected_texts:
            counts["reserve_duplicate_text_conflicts"] += 1
            continue
        selected_ids.add(record_id)
        groups.add(row["product_id"])
        selected_texts.add(text)
        support[label] += 1
        selected.append({"record_id": record_id, "text": row["text"],
                         "sentiment_label": label, "rating": row["rating"],
                         "group_id": row["product_id"]})
    if any(support[label] != per_class for label in LABELS):
        raise RuntimeError(f"Reserve exhausted; class support: {dict(support)}")
    if len(groups) != len(selected) or len(selected_texts) != len(selected):
        raise AssertionError("Output groups and normalized texts must be unique")
    if selected_texts & reference_texts or selected_texts & contained:
        raise AssertionError("Reference overlap in output")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "dataset_id": "yandex_geo", "test_sha256": sha256_file(output),
        "test_rows": len(selected), "class_support": {label: support[label] for label in LABELS},
        "reference_file_sha256": reference_hashes, "selection_seed": SEED,
        "label_basis": "rating-derived weak labels: 1-2 negative, 3 neutral, 4-5 positive",
        "group_kind": "organization", "distinct_group_ids": len(groups),
        "source": {"dataset": "Geo Reviews Dataset 2023",
                   "url": "https://huggingface.co/datasets/d0rj/geo-reviews-dataset-2023",
                   "revision": REVISION, "declared_license": "MIT",
                   "input_path": str(SOURCE.relative_to(ROOT)), "input_sha256": sha256_file(SOURCE),
                   "organization_id": "source product_id: truncated SHA-256 of name_ru and address"},
        "selection": {"method": f"ascending SHA-256 of UTF-8 '42:<record_id>'; retain {reserve} per class, screen, then greedily fill class quotas in rank order with globally unique organizations and normalized texts",
                      "reserve_per_class": reserve, "candidate_rows": len(candidates),
                      "counts": dict(sorted(counts.items()))},
        "overlap_validation": {"normalization": "shared normalized() helper",
                               "reference_exact_normalized_matches_in_test": 0,
                               "reference_direct_containment_matches_in_test": 0,
                               "containment_direction": "candidate fully inside reference; reverse when reference has >=8 tokens and >=80% of candidate tokens, at whitespace-token boundaries",
                               "distinct_normalized_test_texts": len(selected_texts),
                               "limitations": "Direct normalized containment is not a general near-duplicate or semantic similarity check."},
        "interpretation": "Balanced Russian local-business review sample; sentiment is derived from star ratings, not independently annotated polarity or authenticity. Selection is not representative of source prevalence.",
    }
    if expanded or triple_expanded:
        manifest["expansion"] = {
            "original_test_path": str((PREVIOUS_EXPANDED if triple_expanded else DEFAULT_OUTPUT).relative_to(ROOT)),
            "original_test_sha256": prior_manifest["test_sha256"] if triple_expanded else original_manifest["test_sha256"],
            "original_manifest_sha256": sha256_file(PREVIOUS_MANIFEST if triple_expanded else DEFAULT_MANIFEST),
            "original_test_rows": len(prior_expanded) if triple_expanded else len(original),
            "original_rows_preserved_exact_payload": len(prior_expanded) if triple_expanded else len(original),
            "new_rows": len(selected) - (len(prior_expanded) if triple_expanded else len(original)),
            "method": "Preserve the frozen prior test rows first, then add ranked, screened reviews from previously unselected organizations and texts.",
        }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(selected)} rows and manifest; SHA-256 {manifest['test_sha256']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Preserve the frozen 1,500 rows and extend to 7,500")
    parser.add_argument("--triple-expanded", action="store_true", help="Preserve the frozen 7,500 rows and extend to 22,500")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.expanded and args.triple_expanded:
        parser.error("Choose only one expansion mode")
    suffix = "_22500" if args.triple_expanded else "_7500" if args.expanded else ""
    output = args.output or DEFAULT_OUTPUT.with_name(f"yandex_geo_test{suffix}.jsonl")
    manifest = args.manifest or DEFAULT_MANIFEST.with_name(f"yandex_geo{suffix}_manifest.json")
    build(output, manifest, expanded=args.expanded, triple_expanded=args.triple_expanded)


if __name__ == "__main__":
    main()
