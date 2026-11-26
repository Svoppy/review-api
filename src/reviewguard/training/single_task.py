from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

from reviewguard.training.export import ensure_export_dir, write_json
from reviewguard.training.checkpoint_policy import (
    select_checkpoint_state,
    should_stop_for_early_stopping,
)
from reviewguard.training.metrics import compute_task_metrics, label_field_for_task
from reviewguard.training.single_task_config import (
    TASK_LABELS,
    SingleTaskTrainingConfig,
)
from reviewguard.training.runtime import resolve_training_device
from reviewguard.ml.modeling import SingleTaskTransformer as SharedEncoderSingleTaskTransformer
from reviewguard.training.provenance import matched_initialization_digests, record_order_sha256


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


def labeled_records_for_task(records: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
    label_field = label_field_for_task(task)
    return [record for record in records if record.get(label_field) is not None]


class SingleTaskReviewDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        tokenizer: AutoTokenizer,
        max_length: int,
        label_field: str,
        label_to_id: dict[str, int],
        include_labels: bool,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_field = label_field
        self.label_to_id = label_to_id
        self.include_labels = include_labels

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
        item = {
            "record_index": torch.tensor(index, dtype=torch.long),
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }
        if self.include_labels:
            item["labels"] = torch.tensor(
                self.label_to_id[record[self.label_field]],
                dtype=torch.long,
            )
        return item


class SingleTaskTransformerTrainer:
    """Train a single-head Transformer baseline for one classification task."""

    def __init__(self, config: SingleTaskTrainingConfig) -> None:
        if config.task not in TASK_LABELS:
            raise ValueError(f"Unsupported task: {config.task}")
        if config.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1.")

        self.config = config
        self.task = config.task
        self.labels = list(config.labels)
        self.label_field = label_field_for_task(self.task)
        self.label_to_id = {label: index for index, label in enumerate(self.labels)}
        self.id_to_label = {index: label for label, index in self.label_to_id.items()}

        # Seed before model construction so classifier-head initialization is reproducible.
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
        revision_kwargs = (
            {"revision": self.config.model_revision}
            if self.config.model_revision is not None
            else {}
        )
        if self.config.model_architecture == "shared_encoder":
            self.model = SharedEncoderSingleTaskTransformer(
                model_name=self.config.model_name,
                num_labels=len(self.labels),
                dropout=self.config.dropout,
                pooling=self.config.pooling,
                head_type=self.config.head_type,
                model_revision=self.config.model_revision,
                task=self.task,
                preceding_head_num_labels=len(TASK_LABELS["sentiment"]),
            )
        else:
            model_config = AutoConfig.from_pretrained(
                self.config.model_name,
                num_labels=len(self.labels),
                **revision_kwargs,
            )
            if hasattr(model_config, "classifier_dropout"):
                model_config.classifier_dropout = self.config.dropout
            if hasattr(model_config, "hidden_dropout_prob"):
                model_config.hidden_dropout_prob = self.config.dropout
            if hasattr(model_config, "attention_probs_dropout_prob"):
                model_config.attention_probs_dropout_prob = self.config.dropout
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.config.model_name,
                config=model_config,
                **revision_kwargs,
            )
        self.initialization_digests = matched_initialization_digests(
            self.model,
            architecture=self.config.model_architecture,
        )
        if self.config.gradient_checkpointing:
            if self.config.model_architecture == "shared_encoder":
                self.model.encoder.gradient_checkpointing_enable()
            else:
                self.model.gradient_checkpointing_enable()
        self.runtime_device = resolve_training_device(self.config.device)
        self.device = torch.device(self.runtime_device.resolved)
        self.model.to(self.device)

    def _make_loader(
        self,
        records: list[dict[str, Any]],
        *,
        shuffle: bool,
        include_labels: bool,
    ) -> DataLoader:
        dataset = SingleTaskReviewDataset(
            records,
            tokenizer=self.tokenizer,
            max_length=self.config.max_length,
            label_field=self.label_field,
            label_to_id=self.label_to_id,
            include_labels=include_labels,
        )
        generator = None
        if shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.config.random_state)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            generator=generator,
        )

    def _class_weight_tensor(self, records: list[dict[str, Any]]) -> torch.Tensor | None:
        if self.config.class_weight_mode != "balanced":
            return None
        counts = Counter(record[self.label_field] for record in records)
        if len(counts) < 2:
            return None
        total = sum(counts.values())
        weights = [
            total / (len(self.labels) * counts.get(label, total)) if counts.get(label, 0) > 0 else 0.0
            for label in self.labels
        ]
        return torch.tensor(weights, dtype=torch.float)

    def fit(
        self,
        train_records: list[dict[str, Any]],
        *,
        valid_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        labeled_train_records = labeled_records_for_task(train_records, self.task)
        if not labeled_train_records:
            raise ValueError(
                f"No labeled examples available for task '{self.task}' in the training split."
            )

        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        class_weights = self._class_weight_tensor(labeled_train_records)
        train_loader = self._make_loader(
            labeled_train_records,
            shuffle=True,
            include_labels=True,
        )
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
        epoch_record_keys: list[tuple[str, str]] = []

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            batch_count = 0
            optimizer_steps = 0
            total_batches = len(train_loader)
            optimizer.zero_grad(set_to_none=True)

            for batch_index, batch in enumerate(train_loader):
                epoch_record_keys.extend(
                    (
                        str(train_loader.dataset.records[int(index)].get("source") or "unknown"),
                        str(train_loader.dataset.records[int(index)].get("record_id") or ""),
                    )
                    for index in batch["record_index"].tolist()
                )
                batch = {name: tensor.to(self.device) for name, tensor in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                loss = self.config.loss_weight * torch.nn.functional.cross_entropy(
                    outputs.logits,
                    batch["labels"],
                    weight=class_weights.to(self.device) if class_weights is not None else None,
                )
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

            epoch_summary: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": epoch_loss / max(batch_count, 1),
                "labeled_examples": len(labeled_train_records),
                "optimizer_steps": optimizer_steps,
                "learning_rate_end": float(optimizer.param_groups[0]["lr"]),
                "record_order_records": len(epoch_record_keys),
                "record_order_sha256": record_order_sha256(epoch_record_keys),
            }
            epoch_record_keys = []
            if valid_records:
                validation_metrics = self.evaluate(valid_records)
                epoch_summary["validation"] = validation_metrics
                task_metrics = validation_metrics.get(self.task, {})
                validation_score = float(task_metrics.get("macro_f1", 0.0)) if task_metrics else 0.0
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
                "kind": "single_task_epoch",
                "task": self.task,
                "seed": self.config.random_state,
                "epoch": epoch,
                "epochs_configured": self.config.epochs,
                "train_loss": epoch_summary["train_loss"],
                "validation_macro_f1": epoch_summary.get("validation_score"),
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
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "planned_optimizer_steps": total_training_steps,
            "completed_optimizer_steps": sum(
                int(epoch_summary.get("optimizer_steps", 0)) for epoch_summary in history
            ),
            "checkpoint_selection": {
                "policy": self.config.checkpoint_selection_policy,
                "selected_epoch": getattr(self, "selected_checkpoint_epoch", None),
            },
            "task": self.task,
            "epochs": len(history),
            "train_labeled_examples": len(labeled_train_records),
            "train_labeled_examples_by_task": {self.task: len(labeled_train_records)},
            "best_validation_macro_f1": best_validation_score,
            "checkpoint_selection_policy": self.config.checkpoint_selection_policy,
            "selected_checkpoint_epoch": selected_checkpoint_epoch,
            "initialization_sha256": self.initialization_digests,
        }

    def predict(self, records: list[dict[str, Any]]) -> list[str]:
        if not records:
            return []

        probabilities = self.predict_probabilities(records)
        return [self.labels[max(range(len(row)), key=row.__getitem__)] for row in probabilities]

    def predict_probabilities(self, records: list[dict[str, Any]]) -> list[list[float]]:
        if not records:
            return []

        loader = self._make_loader(records, shuffle=False, include_labels=False)
        self.model.eval()
        probabilities: list[list[float]] = []

        with torch.no_grad():
            for batch in loader:
                batch = {name: tensor.to(self.device) for name, tensor in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                probabilities.extend(torch.softmax(outputs.logits, dim=-1).cpu().tolist())

        return probabilities

    def evaluate(self, records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        labeled_records = labeled_records_for_task(records, self.task)
        if not labeled_records:
            return {}

        return compute_task_metrics(
            labeled_records,
            predictions=self.predict(labeled_records),
            task=self.task,
            labels=self.labels,
        )

    def export(self, export_dir: str | Path) -> Path:
        target_dir = ensure_export_dir(export_dir)
        if self.config.model_architecture == "shared_encoder":
            self.model.encoder.save_pretrained(target_dir / "encoder")
            torch.save(self.model.state_dict(), target_dir / "model.pt")
        else:
            self.model.save_pretrained(target_dir)
        self.tokenizer.save_pretrained(target_dir)

        metadata = {
            "task": self.task,
            "label_field": self.label_field,
            "labels": self.labels,
            "encoder_model_name": self.config.model_name,
            "encoder_model_revision": self.config.model_revision,
            "encoder_dir": "encoder" if self.config.model_architecture == "shared_encoder" else None,
            "max_length": self.config.max_length,
            "model_architecture": self.config.model_architecture,
            "initialization_sha256": self.initialization_digests,
            "architecture": {
                "pooling": self.config.pooling,
                "head_type": self.config.head_type,
            },
        }
        write_json(target_dir / "metadata.json", metadata)

        manifest = {
            "artifact_type": "single_task_transformer",
            "task": self.task,
            "model_name": self.config.model_name,
            "model_revision": self.config.model_revision,
            "model_architecture": self.config.model_architecture,
            "label_space": self.labels,
            "checkpoint_files": {
                "weights": (
                    "model.pt"
                    if self.config.model_architecture == "shared_encoder"
                    else "model.safetensors or pytorch_model.bin"
                ),
                "config": (
                    "encoder/config.json"
                    if self.config.model_architecture == "shared_encoder"
                    else "config.json"
                ),
                "tokenizer": "tokenizer files in export root",
                "metadata": "metadata.json",
            },
            "training_config": {
                "model_revision": self.config.model_revision,
                "model_architecture": self.config.model_architecture,
                "loss_weight": self.config.loss_weight,
                "pooling": self.config.pooling,
                "head_type": self.config.head_type,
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
                "class_weight_mode": self.config.class_weight_mode,
                "early_stopping_patience": self.config.early_stopping_patience,
                "device_requested": self.runtime_device.requested,
                "device_effective": self.runtime_device.resolved,
                "random_state": self.config.random_state,
            },
            "history": getattr(self, "history", []),
            "consumer_note": "This export contains one task-specific Transformer classifier.",
        }
        write_json(target_dir / "manifest.json", manifest)
        return target_dir
