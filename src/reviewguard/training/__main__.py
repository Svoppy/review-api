from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from reviewguard.analysis.robustness import build_multitask_robustness_report
from reviewguard.data import load_unified_records
from reviewguard.data.audit import build_dataset_audit_report
from reviewguard.training.baseline import BaselineConfig, ClassicalBaselineTrainer
from reviewguard.training.export import write_json
from reviewguard.training.metrics import label_field_for_task
from reviewguard.training.prediction_artifacts import (
    PREDICTION_ARTIFACT_FILENAMES,
    skip_prediction_artifact,
    write_prediction_artifact,
)
from reviewguard.training.runtime import require_accelerator, resolve_training_device
from reviewguard.training.precomputed_splits import load_precomputed_splits
from reviewguard.training.splits import split_unified_records
from reviewguard.ml.datasets import AUTHENTICITY_LABELS, SENTIMENT_LABELS


TASK_CHOICES = ("sentiment", "authenticity")


def _read_model_config(path: str | Path) -> dict:
    import yaml

    config_path = Path(path)
    if not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _add_shared_split_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, dest="input_path")
    parser.add_argument("--export-dir", required=True, dest="export_dir")
    parser.add_argument("--train-size", type=float, default=0.8)
    parser.add_argument("--valid-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Legacy shortcut that sets both split and train seeds when dedicated flags are absent.",
    )
    parser.add_argument(
        "--split-random-state",
        type=int,
        default=None,
        help="Seed for train/validation/test split generation.",
    )
    parser.add_argument(
        "--train-random-state",
        type=int,
        default=None,
        help="Seed for model initialization, dataloader order, and other training-time randomness.",
    )
    parser.add_argument(
        "--split-dir",
        "--precomputed-splits",
        dest="split_dir",
        type=Path,
        default=None,
        help=(
            "Opt in to validated train.jsonl/valid.jsonl/test.jsonl partitions and audit.json "
            "instead of generating the legacy random split."
        ),
    )
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Train/export without computing metrics on the held-out test partition.",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ReviewGuard baselines or multitask models.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    baseline = subparsers.add_parser("baseline", help="Train TF-IDF + LogisticRegression baselines.")
    _add_shared_split_args(baseline)

    multitask = subparsers.add_parser("multitask", help="Train the multitask Transformer scaffold.")
    _add_shared_split_args(multitask)
    multitask.add_argument(
        "--config",
        default="configs/model.multitask.yaml",
        dest="config_path",
        help="Path to YAML config for the multitask trainer.",
    )

    single_task = subparsers.add_parser(
        "single-task",
        help="Train a single-task Transformer baseline for sentiment or authenticity.",
    )
    _add_shared_split_args(single_task)
    single_task.add_argument(
        "--task",
        required=True,
        choices=TASK_CHOICES,
        help="Which task-specific label family to train.",
    )
    single_task.add_argument(
        "--config",
        default="configs/model.multitask.yaml",
        dest="config_path",
        help="Path to YAML config for the single-task trainer.",
    )

    return parser


def _write_report(export_dir: Path, payload: dict) -> None:
    write_json(export_dir / "train_report.json", payload)


def _training_device_report_fields(trainer: Any) -> dict[str, dict[str, str]]:
    runtime_device = trainer.runtime_device
    return {
        "training_device": {
            "requested": runtime_device.requested,
            "effective": runtime_device.resolved,
        }
    }


def _optimizer_step_report_fields(fit_summary: dict[str, Any]) -> dict[str, int]:
    """Expose the planned schedule and actually completed steps at report level."""
    return {
        "planned_optimizer_steps": int(fit_summary["planned_optimizer_steps"]),
        "completed_optimizer_steps": int(fit_summary["completed_optimizer_steps"]),
    }


def _persist_partition_predictions(
    export_dir: str | Path,
    *,
    partition: str,
    records: list[dict[str, Any]],
    task_outputs: dict[str, dict[str, Any]] | None,
    skip_evaluation: bool = False,
) -> dict[str, Any] | None:
    """Write a partition artifact or remove stale output when that partition was skipped."""
    try:
        filename = PREDICTION_ARTIFACT_FILENAMES[partition]
    except KeyError as error:
        raise ValueError(f"Unsupported prediction partition: {partition}") from error
    path = Path(export_dir) / filename
    if skip_evaluation:
        skip_prediction_artifact(path)
        return None
    if not records:
        return write_prediction_artifact(path, records, task_outputs or {})
    if task_outputs is None:
        raise ValueError(f"Predictions are required for evaluated partition {partition!r}.")
    return write_prediction_artifact(path, records, task_outputs)


def _collect_runtime_metadata() -> dict[str, Any]:
    package_versions: dict[str, str | None] = {}
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:
        PackageNotFoundError = Exception  # type: ignore[assignment]
        version = None  # type: ignore[assignment]

    for package_name in ("numpy", "pandas", "scikit-learn", "torch", "transformers", "fastapi"):
        if version is None:
            package_versions[package_name] = None
            continue
        try:
            package_versions[package_name] = version(package_name)
        except PackageNotFoundError:
            package_versions[package_name] = None

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": package_versions,
    }


def _hash_file(path: str | Path) -> str | None:
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_code_snapshot() -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[3]
    relative_paths = (
        "src/reviewguard/training/__main__.py",
        "src/reviewguard/training/multitask.py",
        "src/reviewguard/training/single_task.py",
        "src/reviewguard/training/single_task_config.py",
        "src/reviewguard/training/checkpoint_policy.py",
        "src/reviewguard/training/provenance.py",
        "src/reviewguard/training/precomputed_splits.py",
        "src/reviewguard/training/metrics.py",
        "src/reviewguard/training/splits.py",
        "src/reviewguard/training/runtime.py",
        "src/reviewguard/training/export.py",
        "src/reviewguard/training/prediction_artifacts.py",
        "src/reviewguard/training/baseline.py",
        "src/reviewguard/ml/modeling.py",
        "src/reviewguard/ml/datasets.py",
    )
    digest = hashlib.sha256()
    for relative_path in relative_paths:
        file_path = project_root / relative_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Training code snapshot file is missing: {file_path}")
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return {"sha256": digest.hexdigest(), "files": list(relative_paths)}


def _summarize_input_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    sources: dict[str, int] = {}
    sentiment_labeled = 0
    authenticity_labeled = 0
    for record in records:
        source = str(record.get("source") or "unknown")
        sources[source] = sources.get(source, 0) + 1
        if record.get("sentiment_label") is not None:
            sentiment_labeled += 1
        if record.get("authenticity_label") is not None:
            authenticity_labeled += 1
    return {
        "records": len(records),
        "sources": sources,
        "sentiment_labeled": sentiment_labeled,
        "authenticity_labeled": authenticity_labeled,
    }


def _pick_config_value(*values: Any, default: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return default


def _resolve_split_random_state(
    cli_split_random_state: int | None,
    cli_random_state: int | None,
    raw_config: dict | None = None,
    *,
    task: str | None = None,
) -> int:
    if cli_split_random_state is not None:
        return cli_split_random_state
    if cli_random_state is not None:
        return cli_random_state

    raw_config = raw_config or {}
    if task is not None:
        task_cfg = raw_config.get("single_task", {}).get("tasks", {}).get(task, {})
        single_task_train_cfg = raw_config.get("single_task", {}).get("train", {})
        configured = _pick_config_value(
            task_cfg.get("split_random_state"),
            single_task_train_cfg.get("split_random_state"),
            raw_config.get("train", {}).get("split_random_state"),
            task_cfg.get("random_state"),
            single_task_train_cfg.get("random_state"),
            raw_config.get("train", {}).get("random_state"),
            default=None,
        )
        if configured is not None:
            return int(configured)

    configured = _pick_config_value(
        raw_config.get("train", {}).get("split_random_state"),
        raw_config.get("train", {}).get("random_state"),
        default=None,
    )
    if configured is not None:
        return int(configured)
    return 42


def _resolve_train_random_state(
    cli_train_random_state: int | None,
    cli_random_state: int | None,
    raw_config: dict | None = None,
    *,
    task: str | None = None,
) -> int:
    if cli_train_random_state is not None:
        return cli_train_random_state
    if cli_random_state is not None:
        return cli_random_state

    raw_config = raw_config or {}
    if task is not None:
        task_cfg = raw_config.get("single_task", {}).get("tasks", {}).get(task, {})
        single_task_train_cfg = raw_config.get("single_task", {}).get("train", {})
        configured = _pick_config_value(
            task_cfg.get("train_random_state"),
            single_task_train_cfg.get("train_random_state"),
            raw_config.get("train", {}).get("train_random_state"),
            task_cfg.get("random_state"),
            single_task_train_cfg.get("random_state"),
            raw_config.get("train", {}).get("random_state"),
            default=None,
        )
        if configured is not None:
            return int(configured)

    configured = _pick_config_value(
        raw_config.get("train", {}).get("train_random_state"),
        raw_config.get("train", {}).get("random_state"),
        default=None,
    )
    if configured is not None:
        return int(configured)
    return 42


def _resolve_single_task_config(raw_config: dict, task: str, *, train_random_state: int) -> Any:
    from reviewguard.training.single_task_config import (
        TASK_LABELS,
        SingleTaskTrainingConfig,
    )

    single_task_cfg = raw_config.get("single_task", {})
    shared_train_cfg = raw_config.get("train", {})
    single_task_train_cfg = single_task_cfg.get("train", {})
    task_cfg = single_task_cfg.get("tasks", {}).get(task, {})

    task_labels = task_cfg.get("labels")
    if not task_labels:
        task_labels = raw_config.get(
            "sentiment_labels" if task == "sentiment" else "authenticity_labels",
            TASK_LABELS[task],
        )

    return SingleTaskTrainingConfig(
        task=task,
        labels=list(task_labels),
        model_name=_pick_config_value(
            task_cfg.get("model_name"),
            raw_config.get("model_name"),
            default=SingleTaskTrainingConfig.model_name,
        ),
        model_revision=_pick_config_value(
            task_cfg.get("model_revision"),
            raw_config.get("model_revision"),
            default=SingleTaskTrainingConfig.model_revision,
        ),
        model_architecture=_pick_config_value(
            task_cfg.get("model_architecture"),
            single_task_cfg.get("model_architecture"),
            raw_config.get("model_architecture"),
            default=SingleTaskTrainingConfig.model_architecture,
        ),
        max_length=_pick_config_value(
            task_cfg.get("max_length"),
            raw_config.get("max_length"),
            default=SingleTaskTrainingConfig.max_length,
        ),
        batch_size=_pick_config_value(
            task_cfg.get("batch_size"),
            single_task_train_cfg.get("batch_size"),
            shared_train_cfg.get("batch_size"),
            default=SingleTaskTrainingConfig.batch_size,
        ),
        learning_rate=_pick_config_value(
            task_cfg.get("learning_rate"),
            single_task_train_cfg.get("learning_rate"),
            shared_train_cfg.get("learning_rate"),
            default=SingleTaskTrainingConfig.learning_rate,
        ),
        weight_decay=_pick_config_value(
            task_cfg.get("weight_decay"),
            single_task_train_cfg.get("weight_decay"),
            shared_train_cfg.get("weight_decay"),
            default=SingleTaskTrainingConfig.weight_decay,
        ),
        epochs=_pick_config_value(
            task_cfg.get("epochs"),
            single_task_train_cfg.get("epochs"),
            shared_train_cfg.get("epochs"),
            default=SingleTaskTrainingConfig.epochs,
        ),
        warmup_ratio=_pick_config_value(
            task_cfg.get("warmup_ratio"),
            single_task_train_cfg.get("warmup_ratio"),
            shared_train_cfg.get("warmup_ratio"),
            default=SingleTaskTrainingConfig.warmup_ratio,
        ),
        scheduler_type=_pick_config_value(
            task_cfg.get("scheduler_type"),
            single_task_train_cfg.get("scheduler_type"),
            shared_train_cfg.get("scheduler_type"),
            default=SingleTaskTrainingConfig.scheduler_type,
        ),
        max_grad_norm=_pick_config_value(
            task_cfg.get("max_grad_norm"),
            single_task_train_cfg.get("max_grad_norm"),
            shared_train_cfg.get("max_grad_norm"),
            default=SingleTaskTrainingConfig.max_grad_norm,
        ),
        gradient_accumulation_steps=_pick_config_value(
            task_cfg.get("gradient_accumulation_steps"),
            single_task_train_cfg.get("gradient_accumulation_steps"),
            shared_train_cfg.get("gradient_accumulation_steps"),
            default=SingleTaskTrainingConfig.gradient_accumulation_steps,
        ),
        gradient_checkpointing=_pick_config_value(
            task_cfg.get("gradient_checkpointing"),
            single_task_train_cfg.get("gradient_checkpointing"),
            shared_train_cfg.get("gradient_checkpointing"),
            default=SingleTaskTrainingConfig.gradient_checkpointing,
        ),
        dropout=_pick_config_value(
            task_cfg.get("dropout"),
            single_task_cfg.get("dropout"),
            raw_config.get("dropout"),
            default=SingleTaskTrainingConfig.dropout,
        ),
        pooling=_pick_config_value(
            task_cfg.get("pooling"),
            single_task_cfg.get("pooling"),
            raw_config.get("pooling"),
            default=SingleTaskTrainingConfig.pooling,
        ),
        head_type=_pick_config_value(
            task_cfg.get("head_type"),
            single_task_cfg.get("head_type"),
            raw_config.get("head_type"),
            default=SingleTaskTrainingConfig.head_type,
        ),
        loss_weight=_pick_config_value(
            task_cfg.get("loss_weight"),
            single_task_cfg.get("loss_weight"),
            default=SingleTaskTrainingConfig.loss_weight,
        ),
        class_weight_mode=_pick_config_value(
            task_cfg.get("class_weight_mode"),
            single_task_train_cfg.get("class_weight_mode"),
            shared_train_cfg.get("class_weight_mode"),
            default=SingleTaskTrainingConfig.class_weight_mode,
        ),
        early_stopping_patience=_pick_config_value(
            task_cfg.get("early_stopping_patience"),
            single_task_train_cfg.get("early_stopping_patience"),
            shared_train_cfg.get("early_stopping_patience"),
            default=SingleTaskTrainingConfig.early_stopping_patience,
        ),
        checkpoint_selection_policy=_pick_config_value(
            task_cfg.get("checkpoint_selection_policy"),
            single_task_train_cfg.get("checkpoint_selection_policy"),
            shared_train_cfg.get("checkpoint_selection_policy"),
            default=SingleTaskTrainingConfig.checkpoint_selection_policy,
        ),
        device=_pick_config_value(
            task_cfg.get("device"),
            single_task_train_cfg.get("device"),
            shared_train_cfg.get("device"),
            default=SingleTaskTrainingConfig.device,
        ),
        random_state=_pick_config_value(
            train_random_state,
            task_cfg.get("train_random_state"),
            single_task_train_cfg.get("train_random_state"),
            shared_train_cfg.get("train_random_state"),
            task_cfg.get("random_state"),
            single_task_train_cfg.get("random_state"),
            shared_train_cfg.get("random_state"),
            default=SingleTaskTrainingConfig.random_state,
        ),
    )


def _analysis_protocol(raw_config: dict | None = None) -> dict[str, Any]:
    analysis_cfg = (raw_config or {}).get("analysis", {})
    raw_slice_fields = analysis_cfg.get("robustness_slice_fields", ("source", "domain", "language"))
    if not isinstance(raw_slice_fields, (list, tuple)) or not raw_slice_fields:
        raw_slice_fields = ("source", "domain", "language")
    return {
        "robustness_slice_fields": tuple(str(field) for field in raw_slice_fields),
        "robustness_min_support": int(analysis_cfg.get("robustness_min_support", 10)),
    }


def _resolve_execution_device(raw_config: dict, *, task: str | None = None) -> str:
    train_cfg = raw_config.get("train", {})
    single_task_cfg = raw_config.get("single_task", {})
    single_task_train_cfg = single_task_cfg.get("train", {})
    task_cfg = single_task_cfg.get("tasks", {}).get(task, {}) if task else {}
    requested = _pick_config_value(
        task_cfg.get("device"),
        single_task_train_cfg.get("device") if task else None,
        train_cfg.get("device"),
        default="auto",
    )
    runtime_device = resolve_training_device(str(requested))
    experiment_cfg = raw_config.get("experiment", {})
    if bool(experiment_cfg.get("require_accelerator", False)):
        require_accelerator(
            runtime_device,
            experiment_name=str(experiment_cfg.get("name", "This experiment")),
        )
    return runtime_device.resolved


def _split_audit(
    records: list[dict[str, Any]],
    split: dict[str, list[dict[str, Any]]],
    *,
    input_path: str | Path,
    split_random_state: int,
) -> dict[str, Any]:
    return build_dataset_audit_report(
        records,
        split,
        input_path=input_path,
        random_state=split_random_state,
    )


def _resolve_data_split(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    requested_seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], int, dict[str, Any] | None]:
    if args.split_dir is None:
        return (
            split_unified_records(
                records,
                train_size=args.train_size,
                valid_size=args.valid_size,
                test_size=args.test_size,
                random_state=requested_seed,
            ),
            requested_seed,
            None,
        )

    split, provenance = load_precomputed_splits(
        split_dir=args.split_dir,
        input_path=args.input_path,
        input_records=records,
    )
    manifest_seed = provenance.get("split_seed")
    if manifest_seed is None:
        raise ValueError("Precomputed split manifest does not include random_state.")
    if requested_seed != int(manifest_seed):
        raise ValueError(
            "Resolved split seed conflicts with the precomputed manifest; specify a matching "
            "--split-random-state (and avoid a conflicting config/default)."
        )
    # When splits are precomputed, the manifest seed is the source of truth;
    # training-time randomness remains controlled by --train-random-state.
    return split, int(manifest_seed), provenance


def _task_predictions_for_records(
    records: list[dict[str, Any]],
    *,
    task: str,
    predictions: list[str],
) -> list[str | None]:
    label_field = label_field_for_task(task)
    aligned: list[str | None] = []
    prediction_iter = iter(predictions)
    for record in records:
        if record.get(label_field) is None:
            aligned.append(None)
            continue
        aligned.append(next(prediction_iter))
    return aligned


def run_baseline(args: argparse.Namespace) -> int:
    records = load_unified_records(args.input_path)
    analysis_protocol = _analysis_protocol()
    split_random_state = _resolve_split_random_state(
        args.split_random_state,
        args.random_state,
    )
    train_random_state = _resolve_train_random_state(
        args.train_random_state,
        args.random_state,
    )
    split, split_random_state, split_provenance = _resolve_data_split(
        args,
        records,
        split_random_state,
    )
    split_audit = _split_audit(
        records,
        split,
        input_path=args.input_path,
        split_random_state=split_random_state,
    )
    trainer = ClassicalBaselineTrainer(BaselineConfig(random_state=train_random_state))
    trainer.fit(split["train"])
    export_dir = trainer.export(args.export_dir)
    test_predictions = (
        trainer.predict(split["test"])
        if split["test"] and not args.skip_test_evaluation
        else {"sentiment": None, "authenticity": None}
    )
    validation_prediction_artifact = _persist_partition_predictions(
        export_dir,
        partition="validation",
        records=split["valid"],
        task_outputs=(trainer.predict_probabilities(split["valid"]) if split["valid"] else {}),
    )
    test_prediction_artifact = _persist_partition_predictions(
        export_dir,
        partition="test",
        records=split["test"],
        task_outputs=(
            trainer.predict_probabilities(split["test"])
            if split["test"] and not args.skip_test_evaluation
            else None
        ),
        skip_evaluation=args.skip_test_evaluation,
    )

    report = {
        "trainer": "baseline",
        "input_path": str(args.input_path),
        "input_sha256": _hash_file(args.input_path),
        "input_summary": _summarize_input_records(records),
        "runtime": _collect_runtime_metadata(),
        "random_state": train_random_state,
        "split_random_state": split_random_state,
        "train_random_state": train_random_state,
        "split_sizes": {name: len(rows) for name, rows in split.items()},
        "split_audit": split_audit,
        **({"split_provenance": split_provenance} if split_provenance else {}),
        "analysis_protocol": analysis_protocol,
        "validation_metrics": trainer.evaluate(split["valid"]) if split["valid"] else {},
        "test_metrics": (
            trainer.evaluate(split["test"])
            if split["test"] and not args.skip_test_evaluation
            else {}
        ),
        "test_evaluation_skipped": args.skip_test_evaluation,
        "prediction_artifacts": {
            "validation": validation_prediction_artifact,
            "test": test_prediction_artifact,
        },
        "robustness": (
            build_multitask_robustness_report(
                split["test"],
                sentiment_predictions=test_predictions["sentiment"],
                authenticity_predictions=test_predictions["authenticity"],
                sentiment_labels=SENTIMENT_LABELS,
                authenticity_labels=AUTHENTICITY_LABELS,
                slice_fields=analysis_protocol["robustness_slice_fields"],
                min_support=analysis_protocol["robustness_min_support"],
            )
            if split["test"] and not args.skip_test_evaluation
            else {}
        ),
    }
    _write_report(export_dir, report)
    return 0


def run_single_task(args: argparse.Namespace) -> int:
    from reviewguard.training.single_task import (
        SingleTaskTransformerTrainer,
        labeled_records_for_task,
    )

    raw_config = _read_model_config(args.config_path)
    execution_device = _resolve_execution_device(raw_config, task=args.task)
    analysis_protocol = _analysis_protocol(raw_config)
    records = load_unified_records(args.input_path)
    split_random_state = _resolve_split_random_state(
        args.split_random_state,
        args.random_state,
        raw_config,
        task=args.task,
    )
    train_random_state = _resolve_train_random_state(
        args.train_random_state,
        args.random_state,
        raw_config,
        task=args.task,
    )
    split, split_random_state, split_provenance = _resolve_data_split(
        args,
        records,
        split_random_state,
    )
    split_audit = _split_audit(
        records,
        split,
        input_path=args.input_path,
        split_random_state=split_random_state,
    )

    trainer_config = _resolve_single_task_config(
        raw_config,
        args.task,
        train_random_state=train_random_state,
    )
    trainer = SingleTaskTransformerTrainer(replace(trainer_config, device=execution_device))
    fit_summary = trainer.fit(split["train"], valid_records=split["valid"] or None)
    export_dir = trainer.export(args.export_dir)
    test_predictions = (
        trainer.predict(labeled_records_for_task(split["test"], args.task))
        if split["test"] and not args.skip_test_evaluation
        else []
    )
    aligned_predictions = (
        _task_predictions_for_records(
            split["test"],
            task=args.task,
            predictions=test_predictions,
        )
        if split["test"] and not args.skip_test_evaluation
        else None
    )
    validation_prediction_artifact = _persist_partition_predictions(
        export_dir,
        partition="validation",
        records=split["valid"],
        task_outputs=(
            {
                args.task: {
                    "labels": trainer.labels,
                    "probabilities": trainer.predict_probabilities(split["valid"]),
                }
            }
            if split["valid"] and labeled_records_for_task(split["valid"], args.task)
            else {}
        ),
    )
    test_prediction_artifact = _persist_partition_predictions(
        export_dir,
        partition="test",
        records=split["test"],
        task_outputs=(
            {
                args.task: {
                    "labels": trainer.labels,
                    "probabilities": trainer.predict_probabilities(split["test"]),
                }
            }
            if (
                split["test"]
                and not args.skip_test_evaluation
                and labeled_records_for_task(split["test"], args.task)
            )
            else None
        ),
        skip_evaluation=args.skip_test_evaluation,
    )

    report = {
        "trainer": "single_task_transformer",
        "task": args.task,
        "model_name": trainer_config.model_name,
        "model_revision": trainer_config.model_revision,
        "config_path": str(Path(args.config_path).resolve()),
        "config_sha256": _hash_file(args.config_path),
        "training_code_snapshot": _training_code_snapshot(),
        **_training_device_report_fields(trainer),
        "input_path": str(args.input_path),
        "input_sha256": _hash_file(args.input_path),
        "input_summary": _summarize_input_records(records),
        "runtime": _collect_runtime_metadata(),
        "random_state": train_random_state,
        "split_random_state": split_random_state,
        "train_random_state": train_random_state,
        "split_sizes": {name: len(rows) for name, rows in split.items()},
        "split_audit": split_audit,
        **({"split_provenance": split_provenance} if split_provenance else {}),
        "labeled_split_sizes": {
            name: len(labeled_records_for_task(rows, args.task)) for name, rows in split.items()
        },
        "analysis_protocol": analysis_protocol,
        "fit_summary": fit_summary,
        **_optimizer_step_report_fields(fit_summary),
        "validation_metrics": trainer.evaluate(split["valid"]) if split["valid"] else {},
        "test_metrics": (
            trainer.evaluate(split["test"])
            if split["test"] and not args.skip_test_evaluation
            else {}
        ),
        "test_evaluation_skipped": args.skip_test_evaluation,
        "prediction_artifacts": {
            "validation": validation_prediction_artifact,
            "test": test_prediction_artifact,
        },
        "robustness": (
            build_multitask_robustness_report(
                split["test"],
                sentiment_predictions=aligned_predictions if args.task == "sentiment" else None,
                authenticity_predictions=aligned_predictions if args.task == "authenticity" else None,
                sentiment_labels=SENTIMENT_LABELS,
                authenticity_labels=AUTHENTICITY_LABELS,
                slice_fields=analysis_protocol["robustness_slice_fields"],
                min_support=analysis_protocol["robustness_min_support"],
            )
            if split["test"] and not args.skip_test_evaluation
            else {}
        ),
    }
    _write_report(export_dir, report)
    return 0


def run_multitask(args: argparse.Namespace) -> int:
    from reviewguard.training.multitask import MultitaskTrainingConfig, MultitaskTrainingScaffold

    raw_config = _read_model_config(args.config_path)
    execution_device = _resolve_execution_device(raw_config)
    analysis_protocol = _analysis_protocol(raw_config)
    records = load_unified_records(args.input_path)
    split_random_state = _resolve_split_random_state(
        args.split_random_state,
        args.random_state,
        raw_config,
    )
    train_random_state = _resolve_train_random_state(
        args.train_random_state,
        args.random_state,
        raw_config,
    )
    split, split_random_state, split_provenance = _resolve_data_split(
        args,
        records,
        split_random_state,
    )
    split_audit = _split_audit(
        records,
        split,
        input_path=args.input_path,
        split_random_state=split_random_state,
    )

    train_cfg = raw_config.get("train", {})
    loss_weights = raw_config.get("loss_weights", {})
    config = MultitaskTrainingConfig(
        model_name=raw_config.get("model_name", MultitaskTrainingConfig.model_name),
        model_revision=raw_config.get("model_revision", MultitaskTrainingConfig.model_revision),
        max_length=raw_config.get("max_length", MultitaskTrainingConfig.max_length),
        batch_size=train_cfg.get("batch_size", MultitaskTrainingConfig.batch_size),
        learning_rate=train_cfg.get("learning_rate", MultitaskTrainingConfig.learning_rate),
        weight_decay=train_cfg.get("weight_decay", MultitaskTrainingConfig.weight_decay),
        epochs=train_cfg.get("epochs", MultitaskTrainingConfig.epochs),
        warmup_ratio=train_cfg.get("warmup_ratio", MultitaskTrainingConfig.warmup_ratio),
        scheduler_type=train_cfg.get("scheduler_type", MultitaskTrainingConfig.scheduler_type),
        max_grad_norm=train_cfg.get("max_grad_norm", MultitaskTrainingConfig.max_grad_norm),
        gradient_accumulation_steps=train_cfg.get(
            "gradient_accumulation_steps",
            MultitaskTrainingConfig.gradient_accumulation_steps,
        ),
        gradient_checkpointing=train_cfg.get(
            "gradient_checkpointing",
            MultitaskTrainingConfig.gradient_checkpointing,
        ),
        dropout=raw_config.get("dropout", MultitaskTrainingConfig.dropout),
        pooling=raw_config.get("pooling", MultitaskTrainingConfig.pooling),
        head_type=raw_config.get("head_type", MultitaskTrainingConfig.head_type),
        sentiment_loss_weight=loss_weights.get(
            "sentiment",
            MultitaskTrainingConfig.sentiment_loss_weight,
        ),
        authenticity_loss_weight=loss_weights.get(
            "authenticity",
            MultitaskTrainingConfig.authenticity_loss_weight,
        ),
        class_weight_mode=train_cfg.get(
            "class_weight_mode",
            MultitaskTrainingConfig.class_weight_mode,
        ),
        train_sampler=train_cfg.get(
            "train_sampler",
            MultitaskTrainingConfig.train_sampler,
        ),
        early_stopping_patience=train_cfg.get(
            "early_stopping_patience",
            MultitaskTrainingConfig.early_stopping_patience,
        ),
        checkpoint_selection_policy=train_cfg.get(
            "checkpoint_selection_policy",
            MultitaskTrainingConfig.checkpoint_selection_policy,
        ),
        device=execution_device,
        random_state=train_random_state,
    )

    trainer = MultitaskTrainingScaffold(config)
    fit_summary = trainer.fit(split["train"], valid_records=split["valid"] or None)
    export_dir = trainer.export(args.export_dir)
    test_predictions = (
        trainer.predict(split["test"])
        if split["test"] and not args.skip_test_evaluation
        else {"sentiment": [], "authenticity": []}
    )
    def multitask_prediction_outputs(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        probabilities = trainer.predict_probabilities(rows)
        return {
            "sentiment": {
                "labels": SENTIMENT_LABELS,
                "probabilities": probabilities["sentiment"],
            },
            "authenticity": {
                "labels": AUTHENTICITY_LABELS,
                "probabilities": probabilities["authenticity"],
            },
        }

    validation_prediction_artifact = _persist_partition_predictions(
        export_dir,
        partition="validation",
        records=split["valid"],
        task_outputs=(multitask_prediction_outputs(split["valid"]) if split["valid"] else {}),
    )
    test_prediction_artifact = _persist_partition_predictions(
        export_dir,
        partition="test",
        records=split["test"],
        task_outputs=(
            multitask_prediction_outputs(split["test"])
            if split["test"] and not args.skip_test_evaluation
            else None
        ),
        skip_evaluation=args.skip_test_evaluation,
    )

    report = {
        "trainer": "multitask",
        "model_name": config.model_name,
        "model_revision": config.model_revision,
        "config_path": str(Path(args.config_path).resolve()),
        "config_sha256": _hash_file(args.config_path),
        "training_code_snapshot": _training_code_snapshot(),
        **_training_device_report_fields(trainer),
        "input_path": str(args.input_path),
        "input_sha256": _hash_file(args.input_path),
        "input_summary": _summarize_input_records(records),
        "runtime": _collect_runtime_metadata(),
        "random_state": train_random_state,
        "split_random_state": split_random_state,
        "train_random_state": train_random_state,
        "split_sizes": {name: len(rows) for name, rows in split.items()},
        "split_audit": split_audit,
        **({"split_provenance": split_provenance} if split_provenance else {}),
        "analysis_protocol": analysis_protocol,
        "fit_summary": fit_summary,
        **_optimizer_step_report_fields(fit_summary),
        "validation_metrics": trainer.evaluate(split["valid"]) if split["valid"] else {},
        "test_metrics": (
            trainer.evaluate(split["test"])
            if split["test"] and not args.skip_test_evaluation
            else {}
        ),
        "test_evaluation_skipped": args.skip_test_evaluation,
        "prediction_artifacts": {
            "validation": validation_prediction_artifact,
            "test": test_prediction_artifact,
        },
        "robustness": (
            build_multitask_robustness_report(
                split["test"],
                sentiment_predictions=test_predictions["sentiment"],
                authenticity_predictions=test_predictions["authenticity"],
                sentiment_labels=SENTIMENT_LABELS,
                authenticity_labels=AUTHENTICITY_LABELS,
                slice_fields=analysis_protocol["robustness_slice_fields"],
                min_support=analysis_protocol["robustness_min_support"],
            )
            if split["test"] and not args.skip_test_evaluation
            else {}
        ),
    }
    _write_report(export_dir, report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "baseline":
        return run_baseline(args)
    if args.command == "single-task":
        return run_single_task(args)
    if args.command == "multitask":
        return run_multitask(args)

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
