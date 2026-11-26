from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


PREDICTION_ARTIFACT_SCHEMA_VERSION = 1
PREDICTION_ARTIFACT_FILENAMES = {
    "validation": "validation_predictions.jsonl",
    "test": "test_predictions.jsonl",
}


def _stable_hash(namespace: str, value: str) -> str:
    payload = json.dumps([namespace, value], ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _entity_group(record: dict[str, Any]) -> tuple[str | None, str | None]:
    source = str(record.get("source") or "unknown")
    for field in ("product_id", "user_id"):
        value = record.get(field)
        if value is not None and str(value).strip():
            return field, _stable_hash(f"entity:{source}:{field}", str(value))
    return None, None


def build_prediction_artifact_rows(
    records: list[dict[str, Any]],
    task_outputs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build text-free, deterministic rows from class-ordered probabilities."""
    normalized_outputs: dict[str, tuple[list[str], list[list[float]]]] = {}
    for task, output in sorted(task_outputs.items()):
        labels = [str(label) for label in output["labels"]]
        probabilities = output["probabilities"]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError(f"{task} output must declare a non-empty unique label order.")
        if len(probabilities) != len(records):
            raise ValueError(f"{task} probabilities must align one-to-one with records.")
        normalized_rows: list[list[float]] = []
        for index, row in enumerate(probabilities):
            if len(row) != len(labels):
                raise ValueError(
                    f"{task} probability row {index} has {len(row)} values for {len(labels)} labels."
                )
            values = [float(value) for value in row]
            if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
                raise ValueError(f"{task} probabilities must be finite values in [0, 1].")
            if not math.isclose(sum(values), 1.0, rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(f"{task} probability row {index} must sum to 1.")
            normalized_rows.append(values)
        normalized_outputs[task] = (labels, normalized_rows)

    rows: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, str]] = set()
    for index, record in enumerate(records):
        tasks: dict[str, Any] = {}
        for task, (labels, probabilities) in normalized_outputs.items():
            true_label = record.get(f"{task}_label")
            if true_label is None:
                continue
            if str(true_label) not in labels:
                raise ValueError(f"{task} true label {true_label!r} is outside the declared label order.")
            values = probabilities[index]
            predicted_index = max(range(len(values)), key=values.__getitem__)
            tasks[task] = {
                "true_label": str(true_label),
                "predicted_label": labels[predicted_index],
                "class_probabilities": [
                    {"label": label, "probability": probability}
                    for label, probability in zip(labels, values)
                ],
            }
        if not tasks:
            continue

        source = str(record.get("source") or "unknown")
        record_id_value = record.get("record_id")
        if record_id_value in (None, ""):
            raise ValueError("Prediction artifact rows require a source-scoped record_id.")
        raw_record_id = str(record_id_value)
        scoped_id = (source, raw_record_id)
        if scoped_id in seen_ids:
            raise ValueError(f"Duplicate source-scoped record_id in prediction artifact: {scoped_id!r}")
        seen_ids.add(scoped_id)
        group_field, group_id = _entity_group(record)
        record_id = _stable_hash(f"record:{source}", raw_record_id)
        rows.append(
            {
                "source": source,
                "record_id": record_id,
                "entity_group_field": group_field,
                "entity_group_id": group_id,
                "tasks": tasks,
            }
        )
    return rows


def write_prediction_artifact(
    artifact_path: str | Path,
    records: list[dict[str, Any]],
    task_outputs: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Atomically write JSONL and return a stable manifest reference."""
    path = Path(artifact_path)
    rows = build_prediction_artifact_rows(records, task_outputs)
    if not rows:
        path.unlink(missing_ok=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
        for row in rows
    )
    encoded = payload.encode("utf-8")
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return {
        "path": path.name,
        "schema_version": PREDICTION_ARTIFACT_SCHEMA_VERSION,
        "rows": len(rows),
        "tasks": sorted({task for row in rows for task in row["tasks"]}),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def skip_prediction_artifact(artifact_path: str | Path) -> None:
    """Remove a stale artifact for a partition deliberately not evaluated."""
    Path(artifact_path).unlink(missing_ok=True)
