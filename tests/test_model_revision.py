from __future__ import annotations

import importlib.util

import pytest


REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"


def test_train_report_records_requested_and_effective_training_device() -> None:
    from types import SimpleNamespace

    from reviewguard.training.__main__ import _training_device_report_fields

    fields = _training_device_report_fields(
        SimpleNamespace(runtime_device=SimpleNamespace(requested="auto", resolved="mps"))
    )

    assert fields == {"training_device": {"requested": "auto", "effective": "mps"}}


def test_training_code_snapshot_hashes_declared_sources() -> None:
    from reviewguard.training.__main__ import _training_code_snapshot

    snapshot = _training_code_snapshot()

    assert len(snapshot["sha256"]) == 64
    assert "src/reviewguard/ml/modeling.py" in snapshot["files"]
    assert "src/reviewguard/training/provenance.py" in snapshot["files"]


def test_single_task_yaml_revision_is_resolved_with_task_override() -> None:
    from reviewguard.training.__main__ import _resolve_single_task_config

    config = _resolve_single_task_config(
        {
            "model_revision": REVISION,
            "single_task": {"tasks": {"sentiment": {"model_revision": "task-revision"}}},
        },
        "sentiment",
        train_random_state=11,
    )

    assert config.model_revision == "task-revision"


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="optional training dependencies are not installed",
)
def test_multitask_transformer_pins_config_and_encoder_revision(monkeypatch) -> None:
    import torch

    from reviewguard.ml import modeling

    events: list[tuple[str, str | None]] = []
    encoder_config = type("EncoderConfig", (), {"hidden_size": 4})()

    def fake_config_from_pretrained(model_name, **kwargs):
        events.append(("config", kwargs.get("revision")))
        return encoder_config

    def fake_model_from_pretrained(model_name, *, config, **kwargs):
        events.append(("model", kwargs.get("revision")))
        return torch.nn.Linear(config.hidden_size, config.hidden_size)

    monkeypatch.setattr(modeling.AutoConfig, "from_pretrained", fake_config_from_pretrained)
    monkeypatch.setattr(modeling.AutoModel, "from_pretrained", fake_model_from_pretrained)

    model = modeling.MultiTaskTransformer("FacebookAI/xlm-roberta-base", model_revision=REVISION)

    assert events == [("config", REVISION), ("model", REVISION)]
    assert model.encoder_model_revision == REVISION


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="optional training dependencies are not installed",
)
def test_single_task_trainer_pins_tokenizer_config_and_model(monkeypatch) -> None:
    from reviewguard.training import single_task

    events: list[tuple[str, str | None]] = []
    monkeypatch.setattr(single_task.torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(single_task.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        single_task.AutoTokenizer,
        "from_pretrained",
        lambda model_name, **kwargs: events.append(("tokenizer", kwargs.get("revision"))) or object(),
    )
    monkeypatch.setattr(
        single_task.AutoConfig,
        "from_pretrained",
        lambda model_name, **kwargs: events.append(("config", kwargs.get("revision")))
        or type("Config", (), {"num_labels": 3})(),
    )

    class DummyModel:
        def to(self, device):
            return self

    monkeypatch.setattr(
        single_task.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda model_name, **kwargs: events.append(("model", kwargs.get("revision")))
        or DummyModel(),
    )

    single_task.SingleTaskTransformerTrainer(
        single_task.SingleTaskTrainingConfig(
            task="sentiment",
            labels=["negative", "neutral", "positive"],
            model_revision=REVISION,
        )
    )

    assert events == [("tokenizer", REVISION), ("config", REVISION), ("model", REVISION)]


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="optional training dependencies are not installed",
)
def test_multitask_trainer_passes_pinned_revision_to_tokenizer_and_model(monkeypatch) -> None:
    from reviewguard.training import multitask

    events: list[tuple[str, str | None]] = []
    monkeypatch.setattr(multitask.torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(multitask.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        multitask.AutoTokenizer,
        "from_pretrained",
        lambda model_name, **kwargs: events.append(("tokenizer", kwargs.get("revision"))) or object(),
    )

    class DummyModel:
        encoder = multitask.torch.nn.Identity()
        sentiment_head = multitask.torch.nn.Linear(1, 1)
        authenticity_head = multitask.torch.nn.Linear(1, 1)

        def to(self, device):
            return self

    monkeypatch.setattr(
        multitask,
        "MultiTaskTransformer",
        lambda **kwargs: events.append(("model", kwargs.get("model_revision"))) or DummyModel(),
    )

    multitask.MultitaskTrainingScaffold(
        multitask.MultitaskTrainingConfig(model_revision=REVISION, device="cpu")
    )

    assert events == [("tokenizer", REVISION), ("model", REVISION)]


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="optional training dependencies are not installed",
)
def test_article_configs_pin_the_expected_model_revision() -> None:
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    for relative_path in (
        "configs/model.article30k.v2-pilot.yaml",
        "configs/model.article30k.mac_m2_16gb.yaml",
        "configs/model.article30k.matched.yaml",
    ):
        config = yaml.safe_load((root / relative_path).read_text())
        assert config["model_revision"] == REVISION

    matched = yaml.safe_load((root / "configs/model.article30k.matched.yaml").read_text())
    assert matched["train"]["train_sampler"] == "shuffle"
    assert matched["train"]["checkpoint_selection_policy"] == "last"
    assert matched["single_task"]["model_architecture"] == "shared_encoder"
    assert matched["loss_weights"] == {"sentiment": 0.5, "authenticity": 0.5}
