from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "build_matched_architecture_dataset.py"
)
SPEC = importlib.util.spec_from_file_location("build_matched_architecture_dataset", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_builder_keeps_only_common_label_rows_and_audits_support() -> None:
    records = [
        {
            "source": "maide_up",
            "record_id": "m-1",
            "product_id": "hotel-a",
            "sentiment_label": "positive",
            "authenticity_label": "authentic",
        },
        {
            "source": "maide_up",
            "record_id": "m-2",
            "product_id": "hotel-b",
            "sentiment_label": "negative",
            "authenticity_label": "fake",
        },
        {
            "source": "wildberries",
            "record_id": "w-1",
            "product_id": "product-1",
            "sentiment_label": "positive",
            "authenticity_label": None,
        },
    ]

    selected, audit = MODULE.build_common_label_dataset(records)

    assert [row["record_id"] for row in selected] == ["m-1", "m-2"]
    assert audit["retained_records"] == 2
    assert audit["excluded_records"] == 1
    assert audit["source_counts"] == {"maide_up": 2}
    assert audit["sentiment_counts"] == {"negative": 1, "positive": 1}


@pytest.mark.parametrize(
    "bad_row",
    [
        {
            "source": "wildberries",
            "record_id": "w-1",
            "product_id": "product-1",
            "sentiment_label": "positive",
            "authenticity_label": "authentic",
        },
        {
            "source": "maide_up",
            "record_id": "m-1",
            "product_id": None,
            "sentiment_label": "positive",
            "authenticity_label": "authentic",
        },
        {
            "source": "maide_up",
            "record_id": "m-1",
            "product_id": "hotel-a",
            "sentiment_label": "positive",
            "authenticity_label": "authentic",
        },
    ],
)
def test_builder_rejects_unexpected_source_missing_group_or_duplicate_id(bad_row) -> None:
    rows = [bad_row]
    if bad_row.get("record_id") == "m-1" and bad_row.get("product_id") == "hotel-a":
        rows.append(dict(bad_row))

    with pytest.raises(ValueError):
        MODULE.build_common_label_dataset(rows)
