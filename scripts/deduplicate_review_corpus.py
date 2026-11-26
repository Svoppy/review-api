from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def normalize_review_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate_against_reference(
    source_path: Path,
    reference_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    exact_reference: set[str] = set()
    normalized_reference: set[str] = set()
    with reference_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            text = json.loads(line).get("text", "")
            exact_reference.add(str(text))
            normalized_reference.add(normalize_review_text(text))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_rows = 0
    kept_rows = 0
    exact_matches = 0
    normalized_matches = 0
    source_exact_duplicates = 0
    source_normalized_duplicates = 0
    seen_source_exact: set[str] = set()
    seen_source_normalized: set[str] = set()
    with source_path.open("r", encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as output:
        for line in source:
            if not line.strip():
                continue
            source_rows += 1
            record = json.loads(line)
            text = str(record.get("text", ""))
            normalized = normalize_review_text(text)
            exact_match = text in exact_reference
            normalized_match = normalized in normalized_reference
            exact_matches += int(exact_match)
            normalized_matches += int(normalized_match)
            source_exact_duplicate = text in seen_source_exact
            source_normalized_duplicate = normalized in seen_source_normalized
            source_exact_duplicates += int(source_exact_duplicate)
            source_normalized_duplicates += int(source_normalized_duplicate)
            seen_source_exact.add(text)
            seen_source_normalized.add(normalized)
            if normalized_match or source_normalized_duplicate:
                continue
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept_rows += 1

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "source_rows": source_rows,
        "reference_path": str(reference_path),
        "reference_sha256": sha256_file(reference_path),
        "reference_texts_exact": len(exact_reference),
        "reference_texts_normalized": len(normalized_reference),
        "exact_text_matches_removed_or_overlapping": exact_matches,
        "normalized_text_matches_removed": normalized_matches,
        "source_exact_duplicate_rows": source_exact_duplicates,
        "source_normalized_duplicate_rows_removed": source_normalized_duplicates,
        "output_path": str(output_path),
        "output_rows": kept_rows,
        "output_sha256": sha256_file(output_path),
        "method": "remove normalized text overlaps with the reference corpus and subsequent normalized duplicates within the source corpus; preserve the first source occurrence",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remove review texts that overlap a reference corpus."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()

    audit = deduplicate_against_reference(args.input, args.reference, args.output)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {audit['output_rows']} of {audit['source_rows']} records; "
        f"removed {audit['normalized_text_matches_removed']} reference overlaps"
    )
    print(f"wrote audit to {args.audit_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
