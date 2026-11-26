"""Build the common-label corpus for a matched MTL vs single-task study."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from reviewguard.data import load_unified_records


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_common_label_dataset(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected = [
        row
        for row in records
        if row.get("sentiment_label") is not None
        and row.get("authenticity_label") is not None
    ]
    sources = Counter(str(row.get("source") or "unknown") for row in selected)
    if set(sources) != {"maide_up"}:
        raise ValueError(
            "The current matched-label protocol expects only the MAiDE-up source; "
            f"found {dict(sources)}. Review the target definition before continuing."
        )
    missing_product = sum(
        row.get("product_id") is None or not str(row.get("product_id")).strip()
        for row in selected
    )
    if missing_product:
        raise ValueError(
            f"{missing_product} common-label rows lack product_id; group-heldout matching is invalid."
        )
    record_ids = [str(row.get("record_id") or "") for row in selected]
    if any(not record_id for record_id in record_ids) or len(set(record_ids)) != len(record_ids):
        raise ValueError("Common-label rows must have non-empty unique record_id values.")

    audit = {
        "kind": "matched_architecture_common_label_dataset",
        "schema_version": 1,
        "input_records": len(records),
        "retained_records": len(selected),
        "excluded_records": len(records) - len(selected),
        "source_counts": dict(sorted(sources.items())),
        "sentiment_counts": dict(
            sorted(Counter(str(row["sentiment_label"]) for row in selected).items())
        ),
        "authenticity_counts": dict(
            sorted(Counter(str(row["authenticity_label"]) for row in selected).items())
        ),
        "missing_product_id_records": missing_product,
    }
    return selected, audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args(argv)

    records = load_unified_records(args.input)
    selected, audit = build_common_label_dataset(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    audit.update(
        {
            "input_path": str(args.input.resolve()),
            "input_sha256": sha256(args.input),
            "output_path": str(args.output.resolve()),
            "output_sha256": sha256(args.output),
            "builder_script_path": str(Path(__file__).resolve()),
            "builder_script_sha256": sha256(Path(__file__).resolve()),
        }
    )
    args.audit.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
