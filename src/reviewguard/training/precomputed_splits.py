"""Validated loading for the opt-in entity-held-out JSONL partitions."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from reviewguard.data import load_unified_records
from reviewguard.training.splits import _normalized_text


PARTITION_NAMES = ("train", "valid", "test")
MANIFEST_NAME = "audit.json"
EXPECTED_SPLIT_OUTPUTS = {name: f"{name}.jsonl" for name in PARTITION_NAMES}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_signature(record: dict[str, Any]) -> str:
    canonical = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _scoped_record_id(record: dict[str, Any]) -> tuple[str, str] | None:
    record_id = record.get("record_id")
    if record_id in (None, ""):
        return None
    return str(record.get("source") or "unknown"), str(record_id)


def _available_group(record: dict[str, Any], field: str) -> bool:
    value = record.get(field)
    return value is not None and bool(str(value).strip())


def _overlap_count(
    partitions: dict[str, list[dict[str, Any]]],
    key_fn: Any,
) -> dict[str, int]:
    values = {
        name: {key for row in rows if (key := key_fn(row)) is not None}
        for name, rows in partitions.items()
    }
    return {
        f"{left}/{right}": len(values[left] & values[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }


def load_precomputed_splits(
    *,
    split_dir: str | Path,
    input_path: str | Path,
    input_records: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load partitions only when their audit manifest and records match the input.

    The supported manifest is produced by ``scripts/create_group_heldout_splits.py``.
    Every retained row must be a canonical record from the declared input corpus,
    and the only permitted exclusions are rows missing the selected entity ID.
    """

    root = Path(split_dir).resolve()
    source_path = Path(input_path).resolve()
    manifest_path = root / MANIFEST_NAME
    if not root.is_dir():
        raise ValueError(f"Precomputed split directory does not exist: {root}")
    if not manifest_path.is_file():
        raise ValueError(f"Required split audit manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read split audit manifest {manifest_path}: {error}") from error

    if manifest.get("kind") != "group_heldout_split_audit" or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported split audit manifest kind or schema_version.")
    group_field = manifest.get("group_field")
    if group_field not in {"product_id", "user_id"}:
        raise ValueError("Split manifest must declare group_field as product_id or user_id.")
    input_digest = _sha256(source_path)
    if manifest.get("input_sha256") != input_digest:
        raise ValueError(
            "Precomputed split manifest input_sha256 does not match the supplied --input file."
        )
    if manifest.get("input_records") != len(input_records):
        raise ValueError("Split manifest input_records does not match the supplied input corpus.")
    if manifest.get("outputs") != EXPECTED_SPLIT_OUTPUTS:
        raise ValueError("Split manifest outputs must name train.jsonl, valid.jsonl, and test.jsonl.")
    output_hashes = manifest.get("output_sha256")
    if not isinstance(output_hashes, dict) or set(output_hashes) != set(PARTITION_NAMES):
        raise ValueError("Split manifest must include SHA-256 hashes for all three partition files.")

    excluded = [row for row in input_records if not _available_group(row, group_field)]
    retained = [row for row in input_records if _available_group(row, group_field)]
    if manifest.get("retained_records") != len(retained):
        raise ValueError("Manifest retained_records is inconsistent with the selected group field.")
    if manifest.get("excluded_missing_group_records") != len(excluded):
        raise ValueError("Manifest missing-group exclusion count is inconsistent with the input.")
    expected_missing_by_source = dict(
        sorted(Counter(str(row.get("source") or "unknown") for row in excluded).items())
    )
    if manifest.get("excluded_missing_group_by_source") != expected_missing_by_source:
        raise ValueError("Manifest missing-group source counts are inconsistent with the input.")

    partitions: dict[str, list[dict[str, Any]]] = {}
    for name, filename in EXPECTED_SPLIT_OUTPUTS.items():
        path = root / filename
        # Prevent a malformed manifest or symlink from redirecting reads outside split_dir.
        if path.resolve().parent != root or not path.is_file():
            raise ValueError(f"Expected regular partition file is missing or escapes split dir: {path}")
        if output_hashes.get(name) != _sha256(path):
            raise ValueError(f"Partition file checksum does not match the split manifest: {path}")
        rows = load_unified_records(path)
        if not rows:
            raise ValueError(f"Precomputed partition {name!r} is empty.")
        partitions[name] = rows

    normalized_overlap = _overlap_count(partitions, _normalized_text)
    if any(normalized_overlap.values()):
        raise ValueError(f"Normalized text overlaps across precomputed splits: {normalized_overlap}")
    record_id_overlap = _overlap_count(partitions, _scoped_record_id)
    if any(record_id_overlap.values()):
        raise ValueError(f"Source-scoped record_id overlaps across precomputed splits: {record_id_overlap}")

    input_by_id: dict[tuple[str, str], str] = {}
    for row in input_records:
        record_id = _scoped_record_id(row)
        if record_id is not None:
            if record_id in input_by_id:
                raise ValueError(f"Input corpus has duplicate source-scoped record_id: {record_id!r}")
            input_by_id[record_id] = _record_signature(row)

    expected_signatures = Counter(_record_signature(row) for row in retained)
    partition_signatures: Counter[str] = Counter()
    for name, rows in partitions.items():
        for row in rows:
            signature = _record_signature(row)
            partition_signatures[signature] += 1
            record_id = _scoped_record_id(row)
            if record_id is not None and input_by_id.get(record_id) != signature:
                raise ValueError(
                    f"Partition {name!r} contains a record_id missing from or changed versus input: "
                    f"{record_id!r}"
                )
            if record_id is None and signature not in expected_signatures:
                raise ValueError(f"Partition {name!r} contains a record not present in the input corpus.")
    if partition_signatures != expected_signatures:
        raise ValueError(
            "Partition records do not exactly cover the input records with non-missing group IDs "
            "(unexpected, missing, or duplicated records detected)."
        )

    def entity_key(row: dict[str, Any]) -> str | None:
        if not _available_group(row, group_field):
            return None
        source = re.sub(r"[^a-z0-9]+", "_", str(row.get("source") or "unknown").casefold()).strip("_")
        value = re.sub(r"\s+", " ", str(row[group_field]).casefold()).strip()
        return f"{source}|{group_field}:{value}"

    entity_overlap = _overlap_count(partitions, entity_key)
    if any(entity_overlap.values()):
        raise ValueError(f"Requested entity groups overlap across precomputed splits: {entity_overlap}")

    provenance = {
        "kind": "group_heldout_precomputed_split",
        "group_field": group_field,
        "split_seed": manifest.get("random_state"),
        "split_dir": str(root),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "partition_sha256": output_hashes,
        "input_sha256": input_digest,
        "input_records": len(input_records),
        "retained_records": len(retained),
        "excluded_missing_group_records": len(excluded),
        "split_sizes": {name: len(rows) for name, rows in partitions.items()},
        "entity_overlap_counts": entity_overlap,
        "record_id_overlap_counts": record_id_overlap,
        "normalized_text_overlap_counts": normalized_overlap,
    }
    return partitions, provenance
