from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from reviewguard.ml.compat import patch_deberta_v2_for_mps


SUPPORTED_POOLING = {"mean", "cls"}
SUPPORTED_HEAD_TYPES = {"linear", "mlp"}


@dataclass
class MultiTaskOutput:
    sentiment_logits: torch.Tensor
    authenticity_logits: torch.Tensor
    loss: torch.Tensor | None = None


@dataclass
class SingleTaskOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class MultiTaskTransformer(nn.Module):
    """Shared-encoder multitask classifier for sentiment and authenticity."""

    def __init__(
        self,
        model_name: str,
        sentiment_num_labels: int = 3,
        authenticity_num_labels: int = 2,
        dropout: float = 0.1,
        sentiment_loss_weight: float = 1.0,
        authenticity_loss_weight: float = 1.0,
        pooling: str = "mean",
        head_type: str = "linear",
        model_revision: str | None = None,
    ) -> None:
        super().__init__()
        if pooling not in SUPPORTED_POOLING:
            raise ValueError(
                f"Unsupported pooling={pooling!r}; expected one of {sorted(SUPPORTED_POOLING)}."
            )
        if head_type not in SUPPORTED_HEAD_TYPES:
            raise ValueError(
                f"Unsupported head_type={head_type!r}; expected one of {sorted(SUPPORTED_HEAD_TYPES)}."
            )
        revision_kwargs = {"revision": model_revision} if model_revision is not None else {}
        config = AutoConfig.from_pretrained(model_name, **revision_kwargs)
        if getattr(config, "model_type", None) == "deberta-v2":
            patch_deberta_v2_for_mps()
        self.encoder = AutoModel.from_pretrained(
            model_name,
            config=config,
            # Some checkpoints (e.g. mDeBERTa-v3) are stored in fp16; heads are fp32.
            dtype=torch.float32,
            **revision_kwargs,
        )
        hidden_size = config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.sentiment_head = self._build_head(
            hidden_size,
            sentiment_num_labels,
            dropout=dropout,
            head_type=head_type,
        )
        self.authenticity_head = self._build_head(
            hidden_size,
            authenticity_num_labels,
            dropout=dropout,
            head_type=head_type,
        )
        self.sentiment_loss_weight = sentiment_loss_weight
        self.authenticity_loss_weight = authenticity_loss_weight
        self.encoder_model_name = model_name
        self.encoder_model_revision = model_revision
        self.pooling = pooling
        self.head_type = head_type

    @staticmethod
    def _build_head(
        hidden_size: int,
        num_labels: int,
        *,
        dropout: float,
        head_type: str,
    ) -> nn.Module:
        if head_type == "linear":
            return nn.Linear(hidden_size, num_labels)
        return nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0]

        # Mean pooling is more stable across encoder families than relying on CLS conventions.
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        masked = last_hidden_state * mask
        summed = masked.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        sentiment_labels: torch.Tensor | None = None,
        authenticity_labels: torch.Tensor | None = None,
    ) -> MultiTaskOutput:
        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        try:
            encoded = self.encoder(**encoder_kwargs)
        except TypeError:
            encoder_kwargs.pop("token_type_ids", None)
            encoded = self.encoder(**encoder_kwargs)
        pooled = self.dropout(self._pool(encoded.last_hidden_state, attention_mask))

        sentiment_logits = self.sentiment_head(pooled)
        authenticity_logits = self.authenticity_head(pooled)

        loss = None
        if sentiment_labels is not None or authenticity_labels is not None:
            parts = []
            if sentiment_labels is not None:
                parts.append(
                    self.sentiment_loss_weight
                    * nn.functional.cross_entropy(sentiment_logits, sentiment_labels)
                )
            if authenticity_labels is not None:
                parts.append(
                    self.authenticity_loss_weight
                    * nn.functional.cross_entropy(authenticity_logits, authenticity_labels)
                )
            loss = torch.stack(parts).sum() if parts else None

        return MultiTaskOutput(
            sentiment_logits=sentiment_logits,
            authenticity_logits=authenticity_logits,
            loss=loss,
        )

    def export_checkpoint(
        self,
        checkpoint_dir: str | Path,
        *,
        tokenizer,
        sentiment_labels: list[str],
        authenticity_labels: list[str],
        max_length: int,
    ) -> None:
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        encoder_dir = checkpoint_path / "encoder"
        self.encoder.save_pretrained(encoder_dir)
        tokenizer.save_pretrained(checkpoint_path)
        torch.save(self.state_dict(), checkpoint_path / "model.pt")

        metadata = {
            "encoder_model_name": self.encoder_model_name,
            "encoder_model_revision": self.encoder_model_revision,
            "encoder_dir": "encoder",
            "sentiment_labels": sentiment_labels,
            "authenticity_labels": authenticity_labels,
            "max_length": max_length,
            "architecture": {
                "pooling": self.pooling,
                "head_type": self.head_type,
            },
        }
        (checkpoint_path / "metadata.json").write_text(json.dumps(metadata, indent=2))

    @classmethod
    def from_exported_checkpoint(cls, checkpoint_dir: str | Path) -> tuple[MultiTaskTransformer, dict]:
        checkpoint_path = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_path / "metadata.json").read_text())
        encoder_dir = checkpoint_path / metadata.get("encoder_dir", "encoder")
        architecture = metadata.get("architecture") or {}

        model = cls(
            model_name=str(encoder_dir),
            sentiment_num_labels=len(metadata["sentiment_labels"]),
            authenticity_num_labels=len(metadata["authenticity_labels"]),
            pooling=str(architecture.get("pooling", "mean")),
            head_type=str(architecture.get("head_type", "linear")),
        )
        model.encoder_model_revision = metadata.get("encoder_model_revision")
        state_dict = torch.load(checkpoint_path / "model.pt", map_location="cpu")
        model.load_state_dict(state_dict)
        return model, metadata


class SingleTaskTransformer(nn.Module):
    """Single-head classifier using the same encoder and pooling as the MTL model."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        dropout: float = 0.1,
        pooling: str = "mean",
        head_type: str = "linear",
        model_revision: str | None = None,
        task: str = "sentiment",
        preceding_head_num_labels: int = 3,
    ) -> None:
        super().__init__()
        if pooling not in SUPPORTED_POOLING:
            raise ValueError(
                f"Unsupported pooling={pooling!r}; expected one of {sorted(SUPPORTED_POOLING)}."
            )
        if head_type not in SUPPORTED_HEAD_TYPES:
            raise ValueError(
                f"Unsupported head_type={head_type!r}; expected one of {sorted(SUPPORTED_HEAD_TYPES)}."
            )
        if task not in {"sentiment", "authenticity"}:
            raise ValueError(
                "Unsupported task={!r}; expected 'sentiment' or 'authenticity'.".format(
                    task
                )
            )
        if preceding_head_num_labels < 1:
            raise ValueError("preceding_head_num_labels must be at least 1.")
        revision_kwargs = {"revision": model_revision} if model_revision is not None else {}
        config = AutoConfig.from_pretrained(model_name, **revision_kwargs)
        if getattr(config, "model_type", None) == "deberta-v2":
            patch_deberta_v2_for_mps()
        self.encoder = AutoModel.from_pretrained(
            model_name,
            config=config,
            # Some checkpoints (e.g. mDeBERTa-v3) are stored in fp16; heads are fp32.
            dtype=torch.float32,
            **revision_kwargs,
        )
        hidden_size = config.hidden_size

        self.dropout = nn.Dropout(dropout)
        if task == "authenticity":
            # Match MultiTaskTransformer's initialization order so the authenticity
            # head starts from the same RNG state for a given seed. This throwaway
            # module intentionally has the same shape as its sentiment head.
            MultiTaskTransformer._build_head(
                hidden_size,
                preceding_head_num_labels,
                dropout=dropout,
                head_type=head_type,
            )
        self.head = MultiTaskTransformer._build_head(
            hidden_size,
            num_labels,
            dropout=dropout,
            head_type=head_type,
        )
        self.encoder_model_name = model_name
        self.encoder_model_revision = model_revision
        self.num_labels = num_labels
        self.pooling = pooling
        self.head_type = head_type
        self.task = task

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0]

        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        masked = last_hidden_state * mask
        summed = masked.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SingleTaskOutput:
        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        try:
            encoded = self.encoder(**encoder_kwargs)
        except TypeError:
            encoder_kwargs.pop("token_type_ids", None)
            encoded = self.encoder(**encoder_kwargs)
        pooled = self.dropout(self._pool(encoded.last_hidden_state, attention_mask))
        logits = self.head(pooled)
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SingleTaskOutput(logits=logits, loss=loss)

    @classmethod
    def from_exported_checkpoint(
        cls,
        checkpoint_dir: str | Path,
    ) -> tuple[SingleTaskTransformer, dict]:
        checkpoint_path = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_path / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("model_architecture") != "shared_encoder":
            raise ValueError("Checkpoint does not contain the shared-encoder single-task architecture.")
        encoder_dir = checkpoint_path / metadata.get("encoder_dir", "encoder")
        architecture = metadata.get("architecture") or {}
        model = cls(
            model_name=str(encoder_dir),
            num_labels=len(metadata["labels"]),
            pooling=str(architecture.get("pooling", "mean")),
            head_type=str(architecture.get("head_type", "linear")),
            task=str(metadata["task"]),
        )
        model.encoder_model_revision = metadata.get("encoder_model_revision")
        state_dict = torch.load(checkpoint_path / "model.pt", map_location="cpu")
        model.load_state_dict(state_dict)
        return model, metadata
