from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from reviewguard.data import map_rating_to_sentiment, normalize_text


DATASET_ID = "d0rj/geo-reviews-dataset-2023"
DATASET_REVISION = "02366bc66bd43aa69e707747487ec8f3c22cac84"
DATASET_LICENSE = "MIT"
DATASET_CARD = f"https://huggingface.co/datasets/{DATASET_ID}"
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")


def _entity_group_id(row: Mapping[str, Any]) -> str:
    # Do not retain the organization's address or name in the output. The
    # digest still supports organization-held-out splits without exposing it.
    entity = "\x1f".join(
        normalize_text(row.get(field, "")).casefold()
        for field in ("name_ru", "address")
    )
    return "org_" + hashlib.sha256(entity.encode("utf-8")).hexdigest()[:20]


def normalize_yandex_row(row: Mapping[str, Any], source_index: int) -> tuple[dict[str, Any] | None, int]:
    text = normalize_text(row.get("text"))
    rating_raw = row.get("rating")
    try:
        rating = int(rating_raw)
    except (TypeError, ValueError):
        return None, 0
    # Yandex documents a 0-5 field. A zero is not a valid star rating for our
    # 1-5 sentiment mapping, so preserve it only in source audit counts.
    if not text or rating not in {1, 2, 3, 4, 5}:
        return None, 0

    text, email_count = EMAIL_RE.subn("[EMAIL]", text)
    text, phone_count = PHONE_RE.subn("[PHONE]", text)
    record = {
        "text": text,
        "source": "yandex_geo",
        "language": "ru",
        "domain": "local_business",
        "sentiment_label": map_rating_to_sentiment(rating),
        "authenticity_label": None,
        "record_id": f"yandex_geo_{source_index:06d}",
        "title": None,
        "product_id": _entity_group_id(row),
        "user_id": None,
        "rating": float(rating),
        "metadata": {
            "dataset": "Geo Reviews Dataset 2023",
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "dataset_license": DATASET_LICENSE,
            "domain_label": normalize_text(row.get("rubrics")) or None,
            "sentiment_label_origin": "rating_heuristic",
            "rating_mapping": "1-2 negative; 3 neutral; 4-5 positive",
            "entity_identifier": "sha256(name_ru + address), truncated; source strings discarded",
        },
    }
    return record, email_count + phone_count


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_dataset(
    rows: Iterable[Mapping[str, Any]],
    output_path: Path,
    *,
    max_rows: int | None = None,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ratings: Counter[str] = Counter()
    sentiments: Counter[str] = Counter()
    rubric_counts: Counter[str] = Counter()
    exact_hashes: set[str] = set()
    normalized_hashes: set[str] = set()
    exact_duplicate_rows = 0
    normalized_duplicate_rows = 0
    group_ids: set[str] = set()
    skipped_invalid = 0
    redacted_matches = 0
    source_rows = 0
    kept_rows = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for source_index, row in enumerate(rows):
            if max_rows is not None and source_rows >= max_rows:
                break
            source_rows += 1
            rating = row.get("rating")
            ratings[str(rating)] += 1
            record, row_redactions = normalize_yandex_row(row, source_index)
            if record is None:
                skipped_invalid += 1
                continue
            redacted_matches += row_redactions
            text = record["text"]
            exact_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            normalized = normalize_text(text).casefold()
            normalized_digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if exact_digest in exact_hashes:
                exact_duplicate_rows += 1
            if normalized_digest in normalized_hashes:
                normalized_duplicate_rows += 1
            exact_hashes.add(exact_digest)
            normalized_hashes.add(normalized_digest)
            group_ids.add(record["product_id"])
            sentiments[record["sentiment_label"]] += 1
            rubric = record["metadata"]["domain_label"]
            if rubric:
                rubric_counts[rubric] += 1
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept_rows += 1

    return {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_card": DATASET_CARD,
        "license": DATASET_LICENSE,
        "collection_purpose": "academic research; separate domain-shift sentiment corpus, not e-commerce authenticity training data",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_rows_read": source_rows,
        "output_rows": kept_rows,
        "excluded_empty_or_invalid_rating_rows": skipped_invalid,
        "rating_counts_in_input": dict(sorted(ratings.items())),
        "sentiment_counts_after_mapping": dict(sorted(sentiments.items())),
        "sentiment_mapping": "rating 1-2=negative, 3=neutral, 4-5=positive; rating 0 excluded",
        "exact_duplicate_rows": exact_duplicate_rows,
        "normalized_duplicate_rows": normalized_duplicate_rows,
        "unique_organization_groups": len(group_ids),
        "pii_redactions_email_or_phone_matches": redacted_matches,
        "top_20_rubrics": rubric_counts.most_common(20),
        "privacy": "organization name/address are not retained; group IDs are truncated SHA-256 digests; user IDs are not present",
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and normalize Yandex's openly published Geo Reviews dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/yandex_geo_reviews.jsonl"),
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=Path("reports/audit/yandex_geo_reviews.audit.json"),
    )
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    dataset = load_dataset(
        DATASET_ID,
        split="train",
        streaming=True,
        revision=DATASET_REVISION,
    )
    audit = build_dataset(dataset, args.output, max_rows=args.max_rows)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {audit['output_rows']} normalized records to {args.output}")
    print(f"wrote audit to {args.audit_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
