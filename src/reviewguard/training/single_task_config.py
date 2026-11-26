from __future__ import annotations

from dataclasses import dataclass

from reviewguard.ml.datasets import AUTHENTICITY_LABELS, SENTIMENT_LABELS
from reviewguard.training.checkpoint_policy import validate_checkpoint_selection_policy


DEFAULT_MODEL_NAME = "FacebookAI/xlm-roberta-base"
DEFAULT_MAX_LENGTH = 256


TASK_LABELS = {
    "sentiment": SENTIMENT_LABELS,
    "authenticity": AUTHENTICITY_LABELS,
}
SUPPORTED_MODEL_ARCHITECTURES = {"hf_sequence_classification", "shared_encoder"}


@dataclass(frozen=True)
class SingleTaskTrainingConfig:
    task: str
    labels: list[str]
    model_name: str = DEFAULT_MODEL_NAME
    model_revision: str | None = None
    model_architecture: str = "hf_sequence_classification"
    max_length: int = DEFAULT_MAX_LENGTH
    batch_size: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 4
    warmup_ratio: float = 0.1
    scheduler_type: str = "linear"
    max_grad_norm: float | None = 1.0
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = False
    dropout: float = 0.1
    pooling: str = "mean"
    head_type: str = "linear"
    loss_weight: float = 1.0
    class_weight_mode: str = "balanced"
    early_stopping_patience: int | None = 2
    checkpoint_selection_policy: str = "best_validation"
    device: str = "auto"
    random_state: int = 42

    def __post_init__(self) -> None:
        validate_checkpoint_selection_policy(self.checkpoint_selection_policy)
        if self.model_architecture not in SUPPORTED_MODEL_ARCHITECTURES:
            raise ValueError(
                "model_architecture must be one of "
                f"{sorted(SUPPORTED_MODEL_ARCHITECTURES)}."
            )
