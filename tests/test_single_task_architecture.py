from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _install_fake_hub(monkeypatch, *, hidden_size: int = 2):
    from reviewguard.ml import modeling

    calls: list[tuple[str, str, dict]] = []
    config = SimpleNamespace(hidden_size=hidden_size)

    class FakeEncoder(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            # [batch, sequence, hidden], with values controlled by input_ids.
            values = input_ids.float().unsqueeze(-1).expand(-1, -1, hidden_size)
            return SimpleNamespace(last_hidden_state=values)

    def fake_config(model_name, **kwargs):
        calls.append(("config", model_name, kwargs))
        return config

    def fake_model(model_name, *, config, **kwargs):
        calls.append(("model", model_name, {"config": config, **kwargs}))
        return FakeEncoder()

    monkeypatch.setattr(modeling.AutoConfig, "from_pretrained", fake_config)
    monkeypatch.setattr(modeling.AutoModel, "from_pretrained", fake_model)
    return modeling, calls


def test_single_task_loads_shared_encoder_at_pinned_revision_and_has_one_head(monkeypatch):
    modeling, calls = _install_fake_hub(monkeypatch)
    revision = "abc123"

    model = modeling.SingleTaskTransformer(
        "example/encoder",
        num_labels=4,
        dropout=0.2,
        pooling="mean",
        head_type="linear",
        model_revision=revision,
    )

    assert calls[0] == ("config", "example/encoder", {"revision": revision})
    assert calls[1][0:2] == ("model", "example/encoder")
    assert calls[1][2]["revision"] == revision
    assert calls[1][2]["config"] is not None
    assert model.encoder_model_name == "example/encoder"
    assert model.encoder_model_revision == revision
    assert model.pooling == "mean"
    assert model.head_type == "linear"
    assert isinstance(model.head, torch.nn.Linear)
    assert model.head.out_features == 4
    assert not hasattr(model, "sentiment_head")
    assert not hasattr(model, "authenticity_head")


@pytest.mark.parametrize(
    ("pooling", "expected"),
    [("mean", [[2.0, 2.0]]), ("cls", [[1.0, 1.0]])],
)
def test_single_task_forward_uses_configured_pooling_and_optional_loss(
    monkeypatch, pooling, expected
):
    modeling, _ = _install_fake_hub(monkeypatch)
    model = modeling.SingleTaskTransformer(
        "example/encoder", num_labels=2, dropout=0.0, pooling=pooling
    )
    with torch.no_grad():
        model.head.weight.copy_(torch.eye(2))
        model.head.bias.zero_()

    result = model(
        input_ids=torch.tensor([[1, 3, 100]]),
        attention_mask=torch.tensor([[1, 1, 0]]),
        labels=torch.tensor([0]),
    )

    assert torch.equal(result.logits, torch.tensor(expected))
    assert result.loss is not None
    assert result.loss.ndim == 0

    no_labels = model(
        input_ids=torch.tensor([[1, 3, 100]]),
        attention_mask=torch.tensor([[1, 1, 0]]),
    )
    assert no_labels.loss is None


def test_single_task_mlp_head_matches_multitask_head_factory(monkeypatch):
    modeling, _ = _install_fake_hub(monkeypatch, hidden_size=3)

    model = modeling.SingleTaskTransformer(
        "example/encoder", num_labels=5, dropout=0.25, head_type="mlp"
    )

    expected = modeling.MultiTaskTransformer._build_head(
        3, 5, dropout=0.25, head_type="mlp"
    )
    assert type(model.head) is type(expected)
    assert [type(module) for module in model.head] == [
        torch.nn.Linear,
        torch.nn.GELU,
        torch.nn.Dropout,
        torch.nn.Linear,
    ]
    assert model.head[0].in_features == 3
    assert model.head[-1].out_features == 5
    assert model.head[2].p == 0.25


def test_shared_encoder_checkpoint_can_be_reloaded(monkeypatch, tmp_path):
    modeling, _ = _install_fake_hub(monkeypatch, hidden_size=3)
    model = modeling.SingleTaskTransformer(
        "example/encoder",
        num_labels=2,
        dropout=0.0,
        pooling="cls",
        head_type="mlp",
        task="authenticity",
    )
    model.head[-1].bias.data.fill_(0.375)
    checkpoint = tmp_path / "shared-single-task"
    checkpoint.mkdir()
    (checkpoint / "encoder").mkdir()
    (checkpoint / "metadata.json").write_text(
        json.dumps(
            {
                "model_architecture": "shared_encoder",
                "encoder_dir": "encoder",
                "task": "authenticity",
                "labels": ["authentic", "fake"],
                "architecture": {"pooling": "cls", "head_type": "mlp"},
            }
        )
    )
    torch.save(model.state_dict(), checkpoint / "model.pt")

    restored, metadata = modeling.SingleTaskTransformer.from_exported_checkpoint(checkpoint)

    assert metadata["task"] == "authenticity"
    assert restored.pooling == "cls"
    assert restored.head_type == "mlp"
    assert torch.equal(restored.head[-1].bias, model.head[-1].bias)


@pytest.mark.parametrize("task", ["sentiment", "authenticity"])
@pytest.mark.parametrize("head_type", ["linear", "mlp"])
def test_single_task_head_initialization_matches_its_multitask_counterpart(
    monkeypatch, task, head_type
):
    modeling, _ = _install_fake_hub(monkeypatch, hidden_size=4)
    seed = 1729
    sentiment_num_labels = 3
    authenticity_num_labels = 2

    torch.manual_seed(seed)
    multitask = modeling.MultiTaskTransformer(
        "example/encoder",
        sentiment_num_labels=sentiment_num_labels,
        authenticity_num_labels=authenticity_num_labels,
        dropout=0.15,
        head_type=head_type,
    )

    torch.manual_seed(seed)
    single_task = modeling.SingleTaskTransformer(
        "example/encoder",
        num_labels=(
            sentiment_num_labels if task == "sentiment" else authenticity_num_labels
        ),
        dropout=0.15,
        head_type=head_type,
        task=task,
        preceding_head_num_labels=sentiment_num_labels,
    )

    multitask_head = (
        multitask.sentiment_head if task == "sentiment" else multitask.authenticity_head
    )
    assert single_task.task == task
    for actual, expected in zip(single_task.head.parameters(), multitask_head.parameters()):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"pooling": "max"}, "Unsupported pooling"),
        ({"head_type": "transformer"}, "Unsupported head_type"),
    ],
)
def test_single_task_rejects_unsupported_architecture_options(monkeypatch, kwargs, message):
    modeling, _ = _install_fake_hub(monkeypatch)
    with pytest.raises(ValueError, match=message):
        modeling.SingleTaskTransformer("example/encoder", num_labels=2, **kwargs)
