from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from reviewguard.training.checkpoint_policy import (
    select_checkpoint_state,
    should_stop_for_early_stopping,
)
from reviewguard.training.multitask import MultitaskTrainingConfig
from reviewguard.training.single_task import SingleTaskTransformerTrainer
from reviewguard.training.single_task_config import TASK_LABELS, SingleTaskTrainingConfig


def test_checkpoint_policy_defaults_to_best_validation_for_both_trainers() -> None:
    assert MultitaskTrainingConfig().checkpoint_selection_policy == "best_validation"
    assert (
        SingleTaskTrainingConfig(task="sentiment", labels=list(TASK_LABELS["sentiment"]))
        .checkpoint_selection_policy
        == "best_validation"
    )


@pytest.mark.parametrize("config_factory", [
    lambda policy: MultitaskTrainingConfig(checkpoint_selection_policy=policy),
    lambda policy: SingleTaskTrainingConfig(
        task="sentiment",
        labels=list(TASK_LABELS["sentiment"]),
        checkpoint_selection_policy=policy,
    ),
])
def test_checkpoint_policy_rejects_unknown_values(config_factory) -> None:
    with pytest.raises(ValueError, match="checkpoint_selection_policy"):
        config_factory("latest")


def test_checkpoint_state_selection_preserves_legacy_and_supports_last() -> None:
    best = {"weight": torch.tensor([1.0])}
    final = {"weight": torch.tensor([2.0])}

    assert select_checkpoint_state(
        "best_validation", best_validation_state=best, final_state=final
    ) is best
    assert select_checkpoint_state(
        "last", best_validation_state=best, final_state=final
    ) is final
    assert select_checkpoint_state(
        "best_validation", best_validation_state=None, final_state=final
    ) is final


def test_last_policy_ignores_validation_early_stopping() -> None:
    assert not should_stop_for_early_stopping(
        "last",
        has_validation=True,
        patience=1,
        epochs_without_improvement=10,
    )
    assert should_stop_for_early_stopping(
        "best_validation",
        has_validation=True,
        patience=1,
        epochs_without_improvement=1,
    )
class _IntegerTokenizer:
    def __call__(self, text: str, **_kwargs):
        return {
            "input_ids": torch.tensor([[int(text)]], dtype=torch.long),
            "attention_mask": torch.tensor([[1]], dtype=torch.long),
        }


def _loader_order(trainer: SingleTaskTransformerTrainer) -> list[int]:
    records = [
        {"text": str(index), "sentiment_label": "positive"}
        for index in range(12)
    ]
    loader = trainer._make_loader(records, shuffle=True, include_labels=True)
    return [int(value) for batch in loader for value in batch["input_ids"][:, 0]]


def test_single_task_shuffle_order_is_seeded_independently_of_global_rng() -> None:
    trainer = object.__new__(SingleTaskTransformerTrainer)
    trainer.config = SimpleNamespace(batch_size=3, random_state=812, max_length=4)
    trainer.task = "sentiment"
    trainer.label_field = "sentiment_label"
    trainer.label_to_id = {label: index for index, label in enumerate(TASK_LABELS["sentiment"])}
    trainer.tokenizer = _IntegerTokenizer()

    first_order = _loader_order(trainer)
    torch.rand(1000)
    second_order = _loader_order(trainer)

    assert first_order == second_order
    assert sorted(first_order) == list(range(12))
