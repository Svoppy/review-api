import importlib
import sys

import pytest

from reviewguard.training.metrics import (
    compute_classification_metrics,
    compute_multitask_metrics,
    compute_task_metrics,
)
from reviewguard.training.splits import split_unified_records


def test_compute_classification_metrics_returns_expected_summary() -> None:
    metrics = compute_classification_metrics(
        ["negative", "neutral", "positive", "positive"],
        ["negative", "neutral", "negative", "positive"],
        labels=["negative", "neutral", "positive"],
    )

    assert metrics.support == 4
    assert metrics.accuracy == 0.75
    assert round(metrics.macro_f1, 4) == 0.7778
    assert metrics.per_label_support == {"negative": 1, "neutral": 1, "positive": 2}
    assert metrics.confusion_matrix == [
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 1],
    ]


def test_supported_label_macro_f1_excludes_classes_absent_from_true_labels() -> None:
    metrics = compute_classification_metrics(
        ["negative", "positive"],
        ["negative", "positive"],
        labels=["negative", "neutral", "positive"],
    )

    assert metrics.macro_f1 == pytest.approx(2 / 3)
    assert metrics.supported_labels == ["negative", "positive"]
    assert metrics.supported_label_macro_f1 == pytest.approx(1.0)
    assert metrics.per_label_support == {"negative": 1, "neutral": 0, "positive": 1}
    assert metrics.confusion_matrix == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]


def test_supported_label_macro_f1_counts_errors_predicted_as_unsupported_class() -> None:
    metrics = compute_classification_metrics(
        ["negative", "positive"],
        ["neutral", "positive"],
        labels=["negative", "neutral", "positive"],
    )

    assert metrics.supported_labels == ["negative", "positive"]
    assert metrics.supported_label_macro_f1 == pytest.approx(0.5)
    assert metrics.macro_f1 == pytest.approx(1 / 3)
    assert metrics.confusion_matrix == [[0, 1, 0], [0, 0, 0], [0, 0, 1]]


def test_compute_multitask_metrics_ignores_missing_labels() -> None:
    records = [
        {
            "text": "good",
            "source": "a",
            "language": "en",
            "domain": "ecommerce",
            "sentiment_label": "positive",
            "authenticity_label": None,
        },
        {
            "text": "bad",
            "source": "a",
            "language": "en",
            "domain": "ecommerce",
            "sentiment_label": None,
            "authenticity_label": "fake",
        },
        {
            "text": "ok",
            "source": "b",
            "language": "ru",
            "domain": "ecommerce",
            "sentiment_label": "neutral",
            "authenticity_label": "authentic",
        },
    ]

    metrics = compute_multitask_metrics(
        records,
        sentiment_predictions=["positive", "negative", "neutral"],
        authenticity_predictions=["fake", "fake", "authentic"],
        sentiment_labels=["negative", "neutral", "positive"],
        authenticity_labels=["authentic", "fake"],
    )

    assert metrics["sentiment"]["support"] == 2
    assert metrics["sentiment"]["accuracy"] == 1.0
    assert metrics["authenticity"]["support"] == 2
    assert metrics["authenticity"]["accuracy"] == 1.0


def test_compute_task_metrics_returns_only_requested_task() -> None:
    records = [
        {
            "text": "great",
            "source": "a",
            "language": "en",
            "domain": "ecommerce",
            "sentiment_label": "positive",
            "authenticity_label": None,
        },
        {
            "text": "fine",
            "source": "a",
            "language": "en",
            "domain": "ecommerce",
            "sentiment_label": "neutral",
            "authenticity_label": "authentic",
        },
    ]

    metrics = compute_task_metrics(
        records,
        predictions=["positive", "negative"],
        task="sentiment",
        labels=["negative", "neutral", "positive"],
    )

    assert set(metrics.keys()) == {"sentiment"}
    assert metrics["sentiment"]["support"] == 2
    assert metrics["sentiment"]["accuracy"] == 0.5


def test_compute_task_metrics_returns_empty_when_task_has_no_labels() -> None:
    records = [
        {
            "text": "great",
            "source": "a",
            "language": "en",
            "domain": "ecommerce",
            "sentiment_label": None,
            "authenticity_label": "authentic",
        }
    ]

    metrics = compute_task_metrics(
        records,
        predictions=["positive"],
        task="sentiment",
        labels=["negative", "neutral", "positive"],
    )

    assert metrics == {}


def test_build_arg_parser_supports_single_task_command() -> None:
    build_arg_parser = importlib.import_module("reviewguard.training.__main__").build_arg_parser
    args = build_arg_parser().parse_args(
        [
            "single-task",
            "--input",
            "data/unified.jsonl",
            "--export-dir",
            "models/sentiment-baseline",
            "--task",
            "sentiment",
        ]
    )

    assert args.command == "single-task"
    assert args.task == "sentiment"
    assert args.config_path == "configs/model.multitask.yaml"
    assert args.random_state is None
    assert args.split_random_state is None
    assert args.train_random_state is None
    assert args.skip_test_evaluation is False


def test_build_arg_parser_supports_skip_test_evaluation_flag() -> None:
    build_arg_parser = importlib.import_module("reviewguard.training.__main__").build_arg_parser
    args = build_arg_parser().parse_args(
        [
            "multitask",
            "--input",
            "data/unified.jsonl",
            "--export-dir",
            "models/multitask",
            "--skip-test-evaluation",
        ]
    )

    assert args.skip_test_evaluation is True


def test_single_task_config_prefers_cli_random_state_over_yaml() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    config = module._resolve_single_task_config(
        {
            "train": {"random_state": 7},
            "single_task": {
                "train": {"random_state": 11},
                "tasks": {"sentiment": {"random_state": 13}},
            },
        },
        "sentiment",
        train_random_state=23,
    )

    assert config.random_state == 23


def test_single_task_config_reads_checkpoint_selection_policy() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    config = module._resolve_single_task_config(
        {
            "single_task": {"train": {"checkpoint_selection_policy": "last"}},
        },
        "sentiment",
        train_random_state=11,
    )

    assert config.checkpoint_selection_policy == "last"


def test_single_task_config_reads_matched_architecture_controls() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    config = module._resolve_single_task_config(
        {
            "model_name": "FacebookAI/xlm-roberta-base",
            "model_revision": "revision-sha",
            "max_length": 192,
            "dropout": 0.1,
            "pooling": "cls",
            "head_type": "mlp",
            "single_task": {
                "model_architecture": "shared_encoder",
                "loss_weight": 0.5,
            },
        },
        "authenticity",
        train_random_state=11,
    )

    assert config.model_architecture == "shared_encoder"
    assert config.loss_weight == 0.5
    assert config.pooling == "cls"
    assert config.head_type == "mlp"
    assert config.model_revision == "revision-sha"


def test_single_task_config_uses_yaml_random_state_when_cli_missing() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    config = module._resolve_single_task_config(
        {
            "train": {"random_state": 7},
            "single_task": {
                "train": {"random_state": 11},
                "tasks": {"sentiment": {"random_state": 13}},
            },
        },
        "sentiment",
        train_random_state=13,
    )

    assert config.random_state == 13


def test_split_random_state_prefers_dedicated_cli_flag() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    split_seed = module._resolve_split_random_state(
        31,
        23,
        {
            "train": {"split_random_state": 19, "random_state": 17},
        },
    )

    assert split_seed == 31


def test_split_random_state_uses_config_when_cli_missing() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    split_seed = module._resolve_split_random_state(
        None,
        None,
        {
            "train": {"split_random_state": 5, "random_state": 7},
            "single_task": {
                "train": {"split_random_state": 9, "random_state": 11},
                "tasks": {"sentiment": {"split_random_state": 15, "random_state": 13}},
            },
        },
        task="sentiment",
    )

    assert split_seed == 15


def test_train_random_state_uses_dedicated_cli_flag_before_legacy() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    train_seed = module._resolve_train_random_state(
        41,
        29,
        {
            "train": {"train_random_state": 17, "random_state": 13},
        },
    )

    assert train_seed == 41


def test_train_random_state_uses_config_when_cli_missing() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    train_seed = module._resolve_train_random_state(
        None,
        None,
        {
            "train": {"train_random_state": 5, "random_state": 7},
            "single_task": {
                "train": {"train_random_state": 9, "random_state": 11},
                "tasks": {"sentiment": {"train_random_state": 15, "random_state": 13}},
            },
        },
        task="sentiment",
    )

    assert train_seed == 15


def test_analysis_protocol_uses_article_grade_defaults_and_config_overrides() -> None:
    module = importlib.import_module("reviewguard.training.__main__")

    default_protocol = module._analysis_protocol()
    overridden_protocol = module._analysis_protocol(
        {
            "analysis": {
                "robustness_slice_fields": ["source", "language"],
                "robustness_min_support": 25,
            }
        }
    )

    assert default_protocol == {
        "robustness_slice_fields": ("source", "domain", "language"),
        "robustness_min_support": 10,
    }
    assert overridden_protocol == {
        "robustness_slice_fields": ("source", "language"),
        "robustness_min_support": 25,
    }


def test_multitask_config_uses_explicit_architecture_options() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    config = module._read_model_config("configs/model.article.yaml")

    assert config["pooling"] == "cls"
    assert config["head_type"] == "mlp"


def test_mac_m2_profile_uses_memory_safe_effective_batch() -> None:
    module = importlib.import_module("reviewguard.training.__main__")
    config = module._read_model_config("configs/model.article30k.mac_m2_16gb.yaml")
    single_task_config = module._resolve_single_task_config(
        config,
        "sentiment",
        train_random_state=42,
    )

    assert config["max_length"] == 192
    assert config["train"]["batch_size"] == 2
    assert config["train"]["gradient_accumulation_steps"] == 4
    assert config["train"]["gradient_checkpointing"] is True
    assert single_task_config.gradient_accumulation_steps == 4
    assert single_task_config.gradient_checkpointing is True


def test_split_unified_records_preserves_all_examples() -> None:
    records = [
        {
            "text": f"review-{index}",
            "source": "demo",
            "language": "en",
            "domain": "ecommerce",
            "sentiment_label": "positive" if index % 2 == 0 else "negative",
            "authenticity_label": "authentic" if index % 2 == 0 else "fake",
        }
        for index in range(10)
    ]

    split = split_unified_records(
        records,
        train_size=0.6,
        valid_size=0.2,
        test_size=0.2,
        random_state=7,
    )

    assert len(split["train"]) == 6
    assert len(split["valid"]) == 2
    assert len(split["test"]) == 2
    assert len(split["train"]) + len(split["valid"]) + len(split["test"]) == len(records)


def test_split_unified_records_keeps_duplicate_texts_in_one_split() -> None:
    records = [
        {
            "record_id": f"id-{index}",
            "text": "Repeated review text" if index in {0, 1} else f"review-{index}",
            "source": "demo",
            "language": "en",
            "domain": "ecommerce",
            "sentiment_label": "positive" if index % 2 == 0 else "negative",
            "authenticity_label": "authentic" if index % 2 == 0 else "fake",
        }
        for index in range(8)
    ]

    split = split_unified_records(records, random_state=13)
    locations = {
        split_name
        for split_name, rows in split.items()
        for row in rows
        if row["text"] == "Repeated review text"
    }

    assert len(locations) == 1


def test_split_unified_records_groups_duplicate_texts_across_sources() -> None:
    records = [
        {
            "record_id": "ru-1",
            "text": "Repeated review text",
            "source": "rureviews",
            "language": "ru",
            "domain": "ecommerce",
            "sentiment_label": "positive",
            "authenticity_label": None,
        },
        {
            "record_id": "maide-1",
            "text": "Repeated review text",
            "source": "maide_up",
            "language": "en",
            "domain": "hospitality",
            "sentiment_label": "positive",
            "authenticity_label": "fake",
        },
        {
            "record_id": "ru-2",
            "text": "unique-a",
            "source": "rureviews",
            "language": "ru",
            "domain": "ecommerce",
            "sentiment_label": "negative",
            "authenticity_label": None,
        },
        {
            "record_id": "maide-2",
            "text": "unique-b",
            "source": "maide_up",
            "language": "en",
            "domain": "hospitality",
            "sentiment_label": "negative",
            "authenticity_label": "authentic",
        },
        {
            "record_id": "ru-3",
            "text": "unique-c",
            "source": "rureviews",
            "language": "ru",
            "domain": "ecommerce",
            "sentiment_label": "positive",
            "authenticity_label": None,
        },
        {
            "record_id": "maide-3",
            "text": "unique-d",
            "source": "maide_up",
            "language": "en",
            "domain": "hospitality",
            "sentiment_label": "positive",
            "authenticity_label": "fake",
        },
    ]

    split = split_unified_records(
        records,
        train_size=0.5,
        valid_size=0.25,
        test_size=0.25,
        random_state=11,
    )
    locations = {
        split_name
        for split_name, rows in split.items()
        for row in rows
        if row["text"] == "Repeated review text"
    }

    assert len(locations) == 1


def test_training_cli_module_import_does_not_require_torch() -> None:
    sys.modules.pop("reviewguard.training.__main__", None)
    module = importlib.import_module("reviewguard.training.__main__")
    assert module.TASK_CHOICES == ("sentiment", "authenticity")


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="optional training dependencies are not installed",
)
def test_single_task_trainer_seeds_before_model_initialization(monkeypatch) -> None:
    import reviewguard.training.single_task as single_task

    events: list[tuple[str, object]] = []

    def fake_manual_seed(seed: int) -> None:
        events.append(("manual_seed", seed))

    monkeypatch.setattr(single_task.torch, "manual_seed", fake_manual_seed)
    monkeypatch.setattr(single_task.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        single_task.AutoTokenizer,
        "from_pretrained",
        lambda model_name: object(),
    )
    monkeypatch.setattr(
        single_task.AutoConfig,
        "from_pretrained",
        lambda model_name, num_labels: type("Cfg", (), {"num_labels": num_labels})(),
    )

    class DummyModel:
        def to(self, device):
            events.append(("model_to", str(device)))

    def fake_model_from_pretrained(model_name, config):
        events.append(("model_init", model_name))
        return DummyModel()

    monkeypatch.setattr(
        single_task.AutoModelForSequenceClassification,
        "from_pretrained",
        fake_model_from_pretrained,
    )

    trainer = single_task.SingleTaskTransformerTrainer(
        single_task.SingleTaskTrainingConfig(
            task="sentiment",
            labels=["negative", "neutral", "positive"],
            random_state=17,
        )
    )

    assert trainer.task == "sentiment"
    assert events[0] == ("manual_seed", 17)
    assert events[1] == ("model_init", trainer.config.model_name)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="optional training dependencies are not installed",
)
def test_multitask_trainer_seeds_before_model_initialization(monkeypatch) -> None:
    import reviewguard.training.multitask as multitask

    events: list[tuple[str, object]] = []

    def fake_manual_seed(seed: int) -> None:
        events.append(("manual_seed", seed))

    monkeypatch.setattr(multitask.torch, "manual_seed", fake_manual_seed)
    monkeypatch.setattr(multitask.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        multitask.AutoTokenizer,
        "from_pretrained",
        lambda model_name: object(),
    )

    class DummyModel:
        encoder = multitask.torch.nn.Identity()
        sentiment_head = multitask.torch.nn.Linear(1, 1)
        authenticity_head = multitask.torch.nn.Linear(1, 1)

        def to(self, device):
            events.append(("model_to", str(device)))

    monkeypatch.setattr(
        multitask,
        "MultiTaskTransformer",
        lambda **kwargs: DummyModel(),
    )

    trainer = multitask.MultitaskTrainingScaffold(
        multitask.MultitaskTrainingConfig(random_state=19)
    )

    assert trainer.config.random_state == 19
    assert events[0] == ("manual_seed", 19)
