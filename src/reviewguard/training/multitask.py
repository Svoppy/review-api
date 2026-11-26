from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer, get_scheduler

from reviewguard.config import settings
from reviewguard.ml.datasets import AUTHENTICITY_LABELS, SENTIMENT_LABELS
from reviewguard.ml.modeling import MultiTaskTransformer
from reviewguard.training.export import ensure_export_dir, write_json
from reviewguard.training.checkpoint_policy import (
    select_checkpoint_state,
    should_stop_for_early_stopping,
    validate_checkpoint_selection_policy,
)
from reviewguard.training.metrics import compute_multitask_metrics
from reviewguard.training.runtime import resolve_training_device
from reviewguard.training.provenance import module_state_sha256, record_order_sha256


def _accumulation_window(
    batch_index: int,
    total_batches: int,
    accumulation_steps: int,
) -> tuple[int, bool]:
    window_start = (batch_index // accumulation_steps) * accumulation_steps
    window_size = min(accumulation_steps, total_batches - window_start)
    should_step = batch_index + 1 == window_start + window_size
    return window_size, should_step


def seed_training_runtime(random_state: int) -> None:
    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class MultitaskTrainingConfig:
    model_name: str = settings.model_name
    model_revision: str | None = None
    max_length: int = settings.max_length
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
    sentiment_loss_weight: float = 1.0
    authenticity_loss_weight: float = 1.0
    class_weight_mode: str = "balanced"
    train_sampler: str = "source_balanced"
    early_stopping_patience: int | None = 2
    checkpoint_selection_policy: str = "best_validation"
    device: str = "auto"
    random_state: int = 42

    def __post_init__(self) -> None:
        validate_checkpoint_selection_policy(self.checkpoint_selection_policy)


class UnifiedReviewDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        tokenizer: AutoTokenizer,
        max_length: int,
        sentiment_labels: list[str] | None = None,
        authenticity_labels: list[str] | None = None,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sentiment_to_id = {
            label: index for index, label in enumerate(sentiment_labels or SENTIMENT_LABELS)
        }
        self.authenticity_to_id = {
            label: index for index, label in enumerate(authenticity_labels or AUTHENTICITY_LABELS)
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        encoded = self.tokenizer(
            record["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        sentiment_label = record.get("sentiment_label")
        authenticity_label = record.get("authenticity_label")
        return {
            "record_index": torch.tensor(index, dtype=torch.long),
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "sentiment_labels": torch.tensor(
                self.sentiment_to_id[sentiment_label] if sentiment_label is not None else -100,
                dtype=torch.long,
            ),
            "authenticity_labels": torch.tensor(
                self.authenticity_to_id[authenticity_label]
                if authenticity_label is not None
                else -100,
                dtype=torch.long,
            ),
        }


class MultitaskTrainingScaffold:
    """Lightweight multitask trainer with export metadata for downstream app wiring."""

    def __init__(self, config: MultitaskTrainingConfig | None = None) -> None:
        self.config = config or MultitaskTrainingConfig()
        if self.config.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1.")
        seed_training_runtime(self.config.random_state)
        tokenizer_kwargs = (
            {"revision": self.config.model_revision}
            if self.config.model_revision is not None
            else {}
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            **tokenizer_kwargs,
        )
        self.model = MultiTaskTransformer(
            model_name=self.config.model_name,
            model_revision=self.config.model_revision,
            sentiment_num_labels=len(SENTIMENT_LABELS),
            authenticity_num_labels=len(AUTHENTICITY_LABELS),
            dropout=self.config.dropout,
            sentiment_loss_weight=self.config.sentiment_loss_weight,
            authenticity_loss_weight=self.config.authenticity_loss_weight,
            pooling=self.config.pooling,
            head_type=self.config.head_type,
        )
        self.initialization_digests = {
            "encoder": module_state_sha256(self.model.encoder),
            "sentiment_head": module_state_sha256(self.model.sentiment_head),
            "authenticity_head": module_state_sha256(self.model.authenticity_head),
        }
        if self.config.gradient_checkpointing:
            self.model.encoder.gradient_checkpointing_enable()
        self.runtime_device = resolve_training_device(self.config.device)
        self.device = torch.device(self.runtime_device.resolved)
        self.model.to(self.device)

    def _make_loader(self, records: list[dict[str, Any]], shuffle: bool) -> DataLoader:
        dataset = UnifiedReviewDataset(
            records,
            tokenizer=self.tokenizer,
            max_length=self.config.max_length,
        )
        generator = None
        sampler = None
        if shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.config.random_state)
            if self.config.train_sampler == "source_balanced":
                source_counts = Counter(str(record.get("source") or "unknown") for record in records)
                sample_weights = [
                    1.0 / source_counts[str(record.get("source") or "unknown")] for record in records
                ]
                sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True,
                    generator=generator,
                )
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            generator=generator,
        )

    def _task_class_weights(self, records: list[dict[str, Any]]) -> dict[str, torch.Tensor | None]:
        if self.config.class_weight_mode != "balanced":
            return {"sentiment": None, "authenticity": None}

        outputs: dict[str, torch.Tensor | None] = {}
        for task, field, labels in (
            ("sentiment", "sentiment_label", SENTIMENT_LABELS),
            ("authenticity", "authenticity_label", AUTHENTICITY_LABELS),
        ):
            counts = Counter(record[field] for record in records if record.get(field) is not None)
            if len(counts) < 2:
                outputs[task] = None
                continue
            total = sum(counts.values())
            weights = [
                total / (len(labels) * counts.get(label, total)) if counts.get(label, 0) > 0 else 0.0
                for label in labels
            ]
            outputs[task] = torch.tensor(weights, dtype=torch.float)
        return outputs

    def _compute_batch_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        class_weights: dict[str, torch.Tensor | None],
    ) -> tuple[torch.Tensor, dict[str, int]]:
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        parts: list[torch.Tensor] = []
        counts = {"sentiment": 0, "authenticity": 0}

        sentiment_mask = batch["sentiment_labels"] != -100
        if sentiment_mask.any():
            parts.append(
                self.config.sentiment_loss_weight
                * torch.nn.functional.cross_entropy(
                    outputs.sentiment_logits[sentiment_mask],
                    batch["sentiment_labels"][sentiment_mask],
                    weight=(
                        class_weights["sentiment"].to(self.device)
                        if class_weights["sentiment"] is not None
                        else None
                    ),
                )
            )
            counts["sentiment"] = int(sentiment_mask.sum().item())

        authenticity_mask = batch["authenticity_labels"] != -100
        if authenticity_mask.any():
            parts.append(
                self.config.authenticity_loss_weight
                * torch.nn.functional.cross_entropy(
                    outputs.authenticity_logits[authenticity_mask],
                    batch["authenticity_labels"][authenticity_mask],
                    weight=(
                        class_weights["authenticity"].to(self.device)
                        if class_weights["authenticity"] is not None
                        else None
                    ),
                )
            )
            counts["authenticity"] = int(authenticity_mask.sum().item())

        if not parts:
            raise ValueError("Encountered a batch with no task labels.")

        return torch.stack(parts).sum(), counts

    def fit(
        self,
        train_records: list[dict[str, Any]],
        *,
        valid_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        class_weights = self._task_class_weights(train_records)
        train_loader = self._make_loader(train_records, shuffle=True)
        optimizer_steps_per_epoch = max(
            math.ceil(len(train_loader) / self.config.gradient_accumulation_steps),
            1,
        )
        total_training_steps = optimizer_steps_per_epoch * self.config.epochs
        warmup_steps = int(total_training_steps * self.config.warmup_ratio)
        scheduler = get_scheduler(
            self.config.scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_training_steps,
        )
        history: list[dict[str, Any]] = []
        best_validation_score: float | None = None
        best_state_dict: dict[str, Any] | None = None
        best_validation_epoch: int | None = None
        epochs_without_improvement = 0
        self._epoch_record_keys: list[tuple[str, str]] = []

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            batch_count = 0
            labeled_counts = {"sentiment": 0, "authenticity": 0}
            optimizer_steps = 0
            total_batches = len(train_loader)
            optimizer.zero_grad(set_to_none=True)

            for batch_index, batch in enumerate(train_loader):
                ordered_keys = [
                    (
                        str(train_loader.dataset.records[int(index)].get("source") or "unknown"),
                        str(train_loader.dataset.records[int(index)].get("record_id") or ""),
                    )
                    for index in batch["record_index"].tolist()
                ]
                self._epoch_record_keys.extend(ordered_keys)
                batch = {name: tensor.to(self.device) for name, tensor in batch.items()}
                loss, counts = self._compute_batch_loss(batch, class_weights=class_weights)
                accumulation_window, should_step = _accumulation_window(
                    batch_index,
                    total_batches,
                    self.config.gradient_accumulation_steps,
                )
                (loss / accumulation_window).backward()
                if should_step:
                    if self.config.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm,
                        )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1

                epoch_loss += float(loss.item())
                batch_count += 1
                labeled_counts["sentiment"] += counts["sentiment"]
                labeled_counts["authenticity"] += counts["authenticity"]

            epoch_summary: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": epoch_loss / max(batch_count, 1),
                "labeled_examples": labeled_counts,
                "optimizer_steps": optimizer_steps,
                "learning_rate_end": float(optimizer.param_groups[0]["lr"]),
                "record_order_records": len(self._epoch_record_keys),
                "record_order_sha256": record_order_sha256(self._epoch_record_keys),
            }
            self._epoch_record_keys = []
            if valid_records:
                validation_metrics = self.evaluate(valid_records)
                epoch_summary["validation"] = validation_metrics
                macro_scores = [
                    float(task_metrics["macro_f1"])
                    for task_metrics in validation_metrics.values()
                    if task_metrics
                ]
                validation_score = float(sum(macro_scores) / len(macro_scores)) if macro_scores else 0.0
                epoch_summary["validation_score"] = validation_score
                if self.config.checkpoint_selection_policy == "best_validation":
                    if best_validation_score is None or validation_score > best_validation_score:
                        best_validation_score = validation_score
                        best_state_dict = copy.deepcopy(self.model.state_dict())
                        best_validation_epoch = epoch
                        epochs_without_improvement = 0
                        epoch_summary["is_best_epoch"] = True
                    else:
                        epochs_without_improvement += 1
            history.append(epoch_summary)
            progress = {
                "kind": "multitask_epoch",
                "seed": self.config.random_state,
                "epoch": epoch,
                "epochs_configured": self.config.epochs,
                "train_loss": epoch_summary["train_loss"],
                "validation_mean_macro_f1": epoch_summary.get("validation_score"),
            }
            print(f"[training-progress] {json.dumps(progress, ensure_ascii=False)}", flush=True)

            if should_stop_for_early_stopping(
                self.config.checkpoint_selection_policy,
                has_validation=bool(valid_records),
                patience=self.config.early_stopping_patience,
                epochs_without_improvement=epochs_without_improvement,
            ):
                break

        final_state_dict = self.model.state_dict()
        selected_state_dict = select_checkpoint_state(
            self.config.checkpoint_selection_policy,
            best_validation_state=best_state_dict,
            final_state=final_state_dict,
        )
        self.model.load_state_dict(selected_state_dict)
        selected_checkpoint_epoch = (
            best_validation_epoch
            if self.config.checkpoint_selection_policy == "best_validation"
            else (history[-1]["epoch"] if history else None)
        )
        self.selected_checkpoint_epoch = selected_checkpoint_epoch

        self.history = history
        return {
            "history": history,
            "model_name": self.config.model_name,
            "model_revision": self.config.model_revision,
            "epochs": len(history),
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "planned_optimizer_steps": total_training_steps,
            "completed_optimizer_steps": sum(
                int(epoch_summary.get("optimizer_steps", 0)) for epoch_summary in history
            ),
            "train_labeled_examples_by_task": dict(labeled_counts),
            "best_validation_mean_macro_f1": best_validation_score,
            "checkpoint_selection_policy": self.config.checkpoint_selection_policy,
            "selected_checkpoint_epoch": selected_checkpoint_epoch,
            "initialization_sha256": self.initialization_digests,
        }

    def predict(self, records: list[dict[str, Any]]) -> dict[str, list[str]]:
        probabilities = self.predict_probabilities(records)
        return {
            task: [labels[max(range(len(row)), key=row.__getitem__)] for row in rows]
            for task, (labels, rows) in {
                "sentiment": (SENTIMENT_LABELS, probabilities["sentiment"]),
                "authenticity": (AUTHENTICITY_LABELS, probabilities["authenticity"]),
            }.items()
        }

    def predict_probabilities(self, records: list[dict[str, Any]]) -> dict[str, list[list[float]]]:
        if not records:
            return {"sentiment": [], "authenticity": []}
        loader = self._make_loader(records, shuffle=False)
        self.model.eval()
        sentiment_probabilities: list[list[float]] = []
        authenticity_probabilities: list[list[float]] = []

        with torch.no_grad():
            for batch in loader:
                batch = {name: tensor.to(self.device) for name, tensor in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                sentiment_probabilities.extend(
                    torch.softmax(outputs.sentiment_logits, dim=-1).cpu().tolist()
                )
                authenticity_probabilities.extend(
                    torch.softmax(outputs.authenticity_logits, dim=-1).cpu().tolist()
                )

        return {
            "sentiment": sentiment_probabilities,
            "authenticity": authenticity_probabilities,
        }

    def evaluate(self, records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        predictions = self.predict(records)
        return compute_multitask_metrics(
            records,
            sentiment_predictions=predictions["sentiment"],
            authenticity_predictions=predictions["authenticity"],
            sentiment_labels=SENTIMENT_LABELS,
            authenticity_labels=AUTHENTICITY_LABELS,
        )

    def export(self, export_dir: str | Path) -> Path:
        target_dir = ensure_export_dir(export_dir)
        self.model.export_checkpoint(
            target_dir,
            tokenizer=self.tokenizer,
            sentiment_labels=list(SENTIMENT_LABELS),
            authenticity_labels=list(AUTHENTICITY_LABELS),
            max_length=self.config.max_length,
        )

        manifest = {
            "artifact_type": "multitask_transformer",
            "model_name": self.config.model_name,
            "model_revision": self.config.model_revision,
            "checkpoint_selection": {
                "policy": self.config.checkpoint_selection_policy,
                "selected_epoch": getattr(self, "selected_checkpoint_epoch", None),
            },
            "initialization_sha256": self.initialization_digests,
            "checkpoint_files": {
                "encoder_dir": "encoder/",
                "tokenizer": "tokenizer files in export root",
                "state_dict": "model.pt",
                "metadata": "metadata.json",
            },
            "label_spaces": {
                "sentiment": SENTIMENT_LABELS,
                "authenticity": AUTHENTICITY_LABELS,
            },
            "training_config": {
                "model_revision": self.config.model_revision,
                "checkpoint_selection_policy": self.config.checkpoint_selection_policy,
                "initialization_sha256": self.initialization_digests,
                "max_length": self.config.max_length,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "weight_decay": self.config.weight_decay,
                "epochs": self.config.epochs,
                "warmup_ratio": self.config.warmup_ratio,
                "scheduler_type": self.config.scheduler_type,
                "max_grad_norm": self.config.max_grad_norm,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                "gradient_checkpointing": self.config.gradient_checkpointing,
                "dropout": self.config.dropout,
                "pooling": self.config.pooling,
                "head_type": self.config.head_type,
                "sentiment_loss_weight": self.config.sentiment_loss_weight,
                "authenticity_loss_weight": self.config.authenticity_loss_weight,
                "class_weight_mode": self.config.class_weight_mode,
                "train_sampler": self.config.train_sampler,
                "early_stopping_patience": self.config.early_stopping_patience,
                "device_requested": self.runtime_device.requested,
                "device_effective": self.runtime_device.resolved,
                "random_state": self.config.random_state,
            },
            "history": getattr(self, "history", []),
            "consumer_note": "The FastAPI app loads this exported directory directly via ReviewAnalyzer.",
        }
        write_json(target_dir / "manifest.json", manifest)
        return target_dir
