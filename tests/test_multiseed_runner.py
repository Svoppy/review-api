from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_runner_module():
    module_path = (
        Path(__file__).resolve().parent.parent / "scripts" / "run_multiseed_experiments.py"
    )
    spec = importlib.util.spec_from_file_location("run_multiseed_experiments", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_build_command_can_skip_test_evaluation() -> None:
    runner = _load_runner_module()
    command = runner.build_command(
        python_executable="python",
        input_path=Path("data/unified.jsonl"),
        config_path=Path("configs/model.yaml"),
        export_dir=Path("models/run"),
        spec=runner.EXPERIMENT_SPECS["multitask"],
        split_seed=42,
        train_seed=11,
        train_size=0.8,
        valid_size=0.1,
        test_size=0.1,
        skip_test_evaluation=True,
    )

    assert "--skip-test-evaluation" in command


def test_skip_existing_refuses_report_with_different_test_policy(tmp_path) -> None:
    runner = _load_runner_module()
    spec = runner.EXPERIMENT_SPECS["multitask"]
    report_path = runner.report_path_for(tmp_path / "models", spec.model_id, 11)
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps({"test_evaluation_skipped": False}))

    try:
        runner.run_one_experiment(
            repo_root=tmp_path,
            python_executable="python",
            input_path=Path("data/input.jsonl"),
            config_path=Path("configs/config.yaml"),
            output_root=tmp_path / "models",
            spec=spec,
            split_seed=42,
            train_seed=11,
            train_size=0.8,
            valid_size=0.1,
            test_size=0.1,
            skip_existing=True,
            skip_test_evaluation=True,
        )
    except ValueError as error:
        assert "test-evaluation policy" in str(error)
    else:
        raise AssertionError("runner reused a report produced with test evaluation enabled")


def test_aggregate_runs_computes_mean_and_std_for_task_metrics() -> None:
    runner = _load_runner_module()
    runs = [
        {
            "model_id": "multitask",
            "train_seed": 11,
            "split_seed": 42,
            "report": {
                "test_metrics": {
                    "sentiment": {
                        "accuracy": 0.70,
                        "macro_f1": 0.68,
                        "supported_label_macro_f1": 0.82,
                        "support": 200,
                        "per_label_support": {"negative": 90, "neutral": 0, "positive": 110},
                    }
                },
                "validation_metrics": {},
            },
        },
        {
            "model_id": "multitask",
            "train_seed": 21,
            "split_seed": 42,
            "report": {
                "test_metrics": {
                    "sentiment": {
                        "accuracy": 0.80,
                        "macro_f1": 0.72,
                        "supported_label_macro_f1": 0.86,
                        "support": 200,
                        "per_label_support": {"negative": 100, "neutral": 0, "positive": 100},
                    }
                },
                "validation_metrics": {},
            },
        },
    ]

    aggregates = runner.aggregate_runs(runs)
    metrics = aggregates["multitask"]["test_metrics"]["sentiment"]

    assert metrics["accuracy"]["n"] == 2
    assert metrics["accuracy"]["mean"] == 0.75
    assert round(metrics["accuracy"]["std"], 6) == 0.070711
    assert metrics["macro_f1"]["values"] == [0.68, 0.72]
    assert metrics["supported_label_macro_f1"]["values"] == [0.82, 0.86]
    assert metrics["class_support"]["neutral"]["mean"] == 0
    assert metrics["supported_labels"] == ["negative", "positive"]


def test_build_markdown_summary_formats_test_metrics_table() -> None:
    runner = _load_runner_module()
    markdown = runner.build_markdown_summary(
        input_path=Path("data/processed/joint_reviews.pilot1k.jsonl"),
        split_seed=42,
        train_seeds=[11, 21, 42],
        aggregates={
            "multitask": {
                "test_metrics": {
                    "authenticity": {
                        "macro_f1": {"mean": 0.8123, "std": 0.0142},
                        "accuracy": {"mean": 0.8300, "std": 0.0100},
                    }
                },
                "validation_metrics": {},
            }
        },
    )

    assert "# Experiment Summary" in markdown
    assert "`multitask`" in markdown
    assert "0.8123 +/- 0.0142" in markdown


def test_build_markdown_summary_skips_test_table_and_shows_validation_support() -> None:
    runner = _load_runner_module()
    markdown = runner.build_markdown_summary(
        input_path=Path("data/processed/joint_reviews.article30k.v2.matched-both-labels.jsonl"),
        split_seed=42,
        train_seeds=[11],
        aggregates={
            "multitask": {
                "validation_metrics": {
                    "sentiment": {
                        "macro_f1": {"mean": 0.62, "std": 0.0},
                        "supported_label_macro_f1": {"mean": 0.93, "std": 0.0},
                        "accuracy": {"mean": 0.93, "std": 0.0},
                        "support": {"mean": 602, "std": 0.0},
                        "class_support": {
                            "negative": {"mean": 284},
                            "neutral": {"mean": 0},
                            "positive": {"mean": 318},
                        },
                    }
                },
                "test_metrics": {},
            }
        },
        test_evaluation_skipped=True,
    )

    assert "one-seed engineering smoke" in markdown
    assert "intentionally skipped" in markdown
    assert "Validation metrics (exploratory)" in markdown
    assert "Class support" in markdown
    assert "neutral: 0" in markdown
    assert "Test Macro-F1" not in markdown
