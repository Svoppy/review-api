from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.create_group_heldout_splits import entity_group_size_summary, split_records


def test_entity_group_size_summary_uses_source_scoped_ids_and_type7_quantiles() -> None:
    records = [
        {"source": "site-a", "product_id": "same-id"},
        {"source": "site-a", "product_id": "group-b"},
        {"source": "site-a", "product_id": "group-b"},
        {"source": "site-b", "product_id": "same-id"},
        {"source": "site-b", "product_id": "same-id"},
        {"source": "site-b", "product_id": "same-id"},
    ]

    summary = entity_group_size_summary(records, "product_id")

    # The coincidentally equal IDs from different sources remain distinct groups:
    # the group sizes are [1, 2, 3], not [2, 4].
    assert summary == {
        "unique_group_ids": 3,
        "min": 1,
        "median": 2.0,
        "p90": 2.8,
        "max": 3,
    }


def test_split_audit_adds_group_summaries_without_changing_schema_or_disjointness() -> None:
    records = [
        {
            "record_id": f"r{group}-{row}",
            "source": "site-a" if group % 2 == 0 else "site-b",
            "product_id": f"product-{group}",
            "text": f"unique review for product {group} row {row}",
            "sentiment_label": "positive",
            "authenticity_label": "human",
        }
        for group in range(60)
        for row in range(1 + group % 3)
    ]

    partitions, audit = split_records(
        records,
        group_field="product_id",
        random_state=42,
        missing_group="error",
    )

    assert set(partitions) == {"train", "valid", "test"}
    assert audit["schema_version"] == 1
    assert audit["entity_overlap_counts"] == {
        "train/valid": 0,
        "train/test": 0,
        "valid/test": 0,
    }
    assert audit["no_entity_overlap"] is True
    assert set(audit["entity_group_size_summary"]) == {"train", "valid", "test"}
    for name, partition in partitions.items():
        summary = audit["entity_group_size_summary"][name]
        assert summary["unique_group_ids"] > 0
        assert summary["min"] >= 1
        assert summary["min"] <= summary["median"] <= summary["max"]
        assert summary["min"] <= summary["p90"] <= summary["max"]
        assert summary["max"] == max(
            sum(1 for row in partition if row["product_id"] == group)
            for group in {row["product_id"] for row in partition}
        )
    # Existing audit contract remains intact for consumers of schema version 1.
    assert "split_sizes" in audit
    assert "split_component_counts" in audit
    assert "normalized_text_overlap_counts" in audit


def test_entity_group_size_summary_reports_zeroes_for_empty_partition() -> None:
    assert entity_group_size_summary([], "user_id") == {
        "unique_group_ids": 0,
        "min": 0,
        "median": 0,
        "p90": 0,
        "max": 0,
    }
