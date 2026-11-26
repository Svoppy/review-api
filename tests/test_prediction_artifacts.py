from __future__ import annotations

import json

import pytest

from reviewguard.training.prediction_artifacts import (
    build_prediction_artifact_rows,
    write_prediction_artifact,
)


def _records() -> list[dict[str, object]]:
    return [
        {
            "source": "maide_up",
            "record_id": "hotel-review-1",
            "product_id": "Hotel A",
            "text": "private review text that must not be exported",
            "sentiment_label": "positive",
            "authenticity_label": "authentic",
        },
        {
            "source": "maide_up",
            "record_id": "hotel-review-2",
            "user_id": "user-group-2",
            "text": "another private review",
            "sentiment_label": "negative",
            "authenticity_label": None,
        },
    ]


def _outputs() -> dict[str, dict[str, object]]:
    return {
        "sentiment": {
            "labels": ["negative", "neutral", "positive"],
            "probabilities": [[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]],
        },
        "authenticity": {
            "labels": ["authentic", "fake"],
            "probabilities": [[0.9, 0.1], [0.25, 0.75]],
        },
    }


def test_prediction_rows_are_text_free_and_keep_class_order() -> None:
    rows = build_prediction_artifact_rows(_records(), _outputs())

    assert len(rows) == 2
    assert set(rows[0]) == {
        "source",
        "record_id",
        "entity_group_field",
        "entity_group_id",
        "tasks",
    }
    assert rows[0]["entity_group_field"] == "product_id"
    assert rows[0]["entity_group_id"].startswith("sha256:")
    assert rows[1]["entity_group_field"] == "user_id"
    assert rows[1]["entity_group_id"].startswith("sha256:")
    assert rows[0]["record_id"].startswith("sha256:")
    assert rows[0]["record_id"] != rows[1]["record_id"]
    assert set(rows[0]["tasks"]) == {"sentiment", "authenticity"}
    assert set(rows[1]["tasks"]) == {"sentiment"}
    assert rows[0]["tasks"]["sentiment"]["predicted_label"] == "positive"
    assert [
        probability["label"]
        for probability in rows[0]["tasks"]["sentiment"]["class_probabilities"]
    ] == ["negative", "neutral", "positive"]
    serialized = json.dumps(rows, ensure_ascii=False)
    assert "private review" not in serialized
    assert "text" not in serialized


def test_entity_group_pseudonym_is_scoped_by_source_and_field() -> None:
    first_record = {
        "source": "source-a",
        "record_id": "row-1",
        "product_id": "same-product-id",
        "sentiment_label": "positive",
    }
    second_record = {**first_record, "source": "source-b", "record_id": "row-2"}
    output = {
        "sentiment": {
            "labels": ["negative", "neutral", "positive"],
            "probabilities": [[0.1, 0.2, 0.7], [0.1, 0.2, 0.7]],
        }
    }

    rows = build_prediction_artifact_rows([first_record, second_record], output)

    assert rows[0]["entity_group_id"] != rows[1]["entity_group_id"]
    assert rows[0]["record_id"] != rows[1]["record_id"]


def test_prediction_artifact_is_deterministic_and_reports_hash(tmp_path) -> None:
    artifact_path = tmp_path / "validation_predictions.jsonl"
    first = write_prediction_artifact(artifact_path, _records(), _outputs())
    first_bytes = artifact_path.read_bytes()
    second = write_prediction_artifact(artifact_path, _records(), _outputs())

    assert first == second
    assert first["rows"] == 2
    assert first["tasks"] == ["authenticity", "sentiment"]
    assert artifact_path.read_bytes() == first_bytes
    assert len(artifact_path.read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize(
    ("records", "outputs", "message"),
    [
        (_records(), {"sentiment": {"labels": ["positive"], "probabilities": [[1.0]]}}, "align"),
        (
            _records(),
            {"sentiment": {"labels": ["positive"], "probabilities": [[0.8], [0.8]]}},
            "sum to 1",
        ),
        (
            [{**_records()[0], "record_id": None}],
            {"sentiment": {"labels": ["positive"], "probabilities": [[1.0]]}},
            "record_id",
        ),
    ],
)
def test_prediction_artifact_rejects_invalid_inputs(records, outputs, message) -> None:
    with pytest.raises(ValueError, match=message):
        build_prediction_artifact_rows(records, outputs)


def test_skipped_prediction_partition_removes_stale_test_artifact(tmp_path) -> None:
    from reviewguard.training.__main__ import _persist_partition_predictions

    artifact_path = tmp_path / "test_predictions.jsonl"
    artifact_path.write_text("stale output\n", encoding="utf-8")

    result = _persist_partition_predictions(
        tmp_path,
        partition="test",
        records=_records(),
        task_outputs=None,
        skip_evaluation=True,
    )

    assert result is None
    assert not artifact_path.exists()
