"""Materialize opt-in entity-held-out splits without training a model.

The splitter keeps source-scoped entity IDs and exact normalized-text duplicates
in the same indivisible component. Records without the requested entity ID are
rejected unless the caller explicitly asks to drop them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from reviewguard.data import load_unified_records


GROUP_FIELDS = {"product_id", "user_id"}
SPLIT_NAMES = ("train", "valid", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_text(record: dict[str, Any]) -> str:
    return re.sub(r"\s+", " ", str(record.get("text") or "").casefold()).strip()


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def entity_key(record: dict[str, Any], field: str) -> str | None:
    value = record.get(field)
    if value is None or not str(value).strip():
        return None
    source = re.sub(r"[^a-z0-9]+", "_", str(record.get("source") or "unknown").casefold()).strip("_")
    normalized_value = re.sub(r"\s+", " ", str(value).casefold()).strip()
    return f"{source}|{field}:{normalized_value}"


def entity_group_size_summary(
    records: list[dict[str, Any]], field: str
) -> dict[str, int | float]:
    """Summarize record counts per source-scoped entity group.

    Percentiles use linear interpolation over the sorted group sizes (the common
    type-7 convention), making the audit independent of optional numeric packages.
    """
    group_sizes = Counter(
        key
        for record in records
        if (key := entity_key(record, field)) is not None
    )
    ordered = sorted(group_sizes.values())
    if not ordered:
        return {
            "unique_group_ids": 0,
            "min": 0,
            "median": 0,
            "p90": 0,
            "max": 0,
        }

    def quantile(probability: float) -> float:
        position = (len(ordered) - 1) * probability
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] + fraction * (ordered[upper] - ordered[lower])

    return {
        "unique_group_ids": len(ordered),
        "min": ordered[0],
        "median": quantile(0.5),
        "p90": quantile(0.9),
        "max": ordered[-1],
    }


def split_records(
    records: list[dict[str, Any]],
    *,
    group_field: str,
    random_state: int,
    missing_group: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if group_field not in GROUP_FIELDS:
        raise ValueError(f"group_field must be one of {sorted(GROUP_FIELDS)}")
    if missing_group not in {"error", "drop"}:
        raise ValueError("missing_group must be 'error' or 'drop'.")

    keyed: list[tuple[dict[str, Any], str]] = []
    missing_by_source: Counter[str] = Counter()
    missing_count = 0
    for record in records:
        key = entity_key(record, group_field)
        if key is None:
            missing_count += 1
            missing_by_source[str(record.get("source") or "unknown")] += 1
            continue
        keyed.append((record, key))
    if missing_count and missing_group == "error":
        source_counts = ", ".join(f"{name}={count}" for name, count in sorted(missing_by_source.items()))
        raise ValueError(
            f"{missing_count} records lack {group_field} ({source_counts}). "
            "Pass --missing-group drop to explicitly exclude them."
        )
    if not keyed:
        raise ValueError("No records with the requested entity ID remain.")

    # Connected components enforce both entity disjointness and exact-text
    # disjointness. A duplicate body shared by two entities joins those entities.
    union_find = UnionFind(len(keyed))
    first_by_entity: dict[str, int] = {}
    first_by_text: dict[str, int] = {}
    for index, (record, key) in enumerate(keyed):
        if key in first_by_entity:
            union_find.union(index, first_by_entity[key])
        else:
            first_by_entity[key] = index
        text = normalized_text(record)
        if text:
            if text in first_by_text:
                union_find.union(index, first_by_text[text])
            else:
                first_by_text[text] = index

    component_ids = [union_find.find(index) for index in range(len(keyed))]
    distinct_components = sorted(set(component_ids))
    if len(distinct_components) < 3:
        raise ValueError(
            f"Need at least 3 independent entity/text components; found {len(distinct_components)}."
        )
    component_to_int = {component: index for index, component in enumerate(distinct_components)}
    groups = [component_to_int[component] for component in component_ids]
    row_indices = list(range(len(keyed)))

    # First reserve about 10% of components for final testing; then reserve 1/9
    # of the remaining records/components for validation (about 10% overall).
    test_splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=random_state)
    train_valid_idx, test_idx = next(test_splitter.split(row_indices, groups=groups))
    train_valid_groups = [groups[index] for index in train_valid_idx]
    valid_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=1 / 9,
        random_state=random_state + 1,
    )
    train_rel_idx, valid_rel_idx = next(
        valid_splitter.split(train_valid_idx, groups=train_valid_groups)
    )
    train_idx = [train_valid_idx[index] for index in train_rel_idx]
    valid_idx = [train_valid_idx[index] for index in valid_rel_idx]

    split = {
        "train": [keyed[index][0] for index in train_idx],
        "valid": [keyed[index][0] for index in valid_idx],
        "test": [keyed[index][0] for index in test_idx],
    }
    keys_by_split = {
        name: {entity_key(record, group_field) for record in partition}
        for name, partition in split.items()
    }
    entity_overlaps = {
        f"{left}/{right}": len(keys_by_split[left] & keys_by_split[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    text_sets = {
        name: {normalized_text(record) for record in partition if normalized_text(record)}
        for name, partition in split.items()
    }
    text_overlaps = {
        f"{left}/{right}": len(text_sets[left] & text_sets[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    components_by_split = {
        name: {groups[index] for index in indices}
        for name, indices in (("train", train_idx), ("valid", valid_idx), ("test", test_idx))
    }
    component_overlaps = {
        f"{left}/{right}": len(components_by_split[left] & components_by_split[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    audit = {
        "kind": "group_heldout_split_audit",
        "schema_version": 1,
        "algorithm": "source-scoped entity groups + exact-normalized-text connected components; GroupShuffleSplit 10% test then 1/9 validation from remainder",
        "group_field": group_field,
        "random_state": random_state,
        "input_records": len(records),
        "retained_records": len(keyed),
        "excluded_missing_group_records": missing_count,
        "excluded_missing_group_by_source": dict(sorted(missing_by_source.items())),
        "independent_components": len(distinct_components),
        "split_sizes": {name: len(partition) for name, partition in split.items()},
        "split_component_counts": {name: len(values) for name, values in components_by_split.items()},
        "entity_group_size_summary": {
            name: entity_group_size_summary(partition, group_field)
            for name, partition in split.items()
        },
        "source_counts": {
            name: dict(sorted(Counter(str(record.get("source") or "unknown") for record in partition).items()))
            for name, partition in split.items()
        },
        "entity_overlap_counts": entity_overlaps,
        "normalized_text_overlap_counts": text_overlaps,
        "component_overlap_counts": component_overlaps,
        "no_entity_overlap": all(value == 0 for value in entity_overlaps.values()),
        "no_normalized_text_overlap": all(value == 0 for value in text_overlaps.values()),
        "no_component_overlap": all(value == 0 for value in component_overlaps.values()),
        "class_counts": {
            name: {
                field: dict(sorted(Counter(str(record.get(field) or "unlabeled") for record in partition).items()))
                for field in ("sentiment_label", "authenticity_label")
            }
            for name, partition in split.items()
        },
    }
    return split, audit


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create reproducible group-held-out JSONL splits; does not train a model."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--group-field", choices=sorted(GROUP_FIELDS), required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--missing-group", choices=("error", "drop"), default="error")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print the full split audit without writing partition files.",
    )
    args = parser.parse_args()

    if not args.dry_run and args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is used.")
    if (
        not args.dry_run
        and args.output_dir is not None
        and args.output_dir.exists()
        and any(args.output_dir.iterdir())
    ):
        parser.error(f"output directory is not empty: {args.output_dir}")
    records = load_unified_records(args.input)
    try:
        partitions, audit = split_records(
            records,
            group_field=args.group_field,
            random_state=args.split_seed,
            missing_group=args.missing_group,
        )
    except ValueError as error:
        parser.error(str(error))

    audit["input_path"] = str(args.input.resolve())
    audit["input_sha256"] = sha256(args.input)
    if args.dry_run:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 0

    assert args.output_dir is not None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_hashes: dict[str, str] = {}
    for name in SPLIT_NAMES:
        output_path = args.output_dir / f"{name}.jsonl"
        output_path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in partitions[name]),
            encoding="utf-8",
        )
        output_hashes[name] = sha256(output_path)
    audit["outputs"] = {name: f"{name}.jsonl" for name in SPLIT_NAMES}
    audit["output_sha256"] = output_hashes
    audit_path = args.output_dir / "audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote group-held-out partitions to {args.output_dir}")
    print(f"group_field={args.group_field}; split_sizes={audit['split_sizes']}")
    print(
        "disjointness: "
        f"entity={audit['no_entity_overlap']}, "
        f"normalized_text={audit['no_normalized_text_overlap']}, "
        f"components={audit['no_component_overlap']}"
    )
    return 0 if audit["no_entity_overlap"] and audit["no_normalized_text_overlap"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
