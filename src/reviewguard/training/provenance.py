from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn


def module_state_sha256(module: nn.Module) -> str:
    """Hash a module state deterministically, including names, dtypes and shapes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        raw = value.view(torch.uint8).numpy().tobytes()
        digest.update(raw)
    return digest.hexdigest()


def matched_initialization_digests(model: Any, *, architecture: str) -> dict[str, str]:
    """Return encoder/head digests for the custom shared-head comparison models."""
    if architecture != "shared_encoder":
        return {}
    if not hasattr(model, "encoder") or not hasattr(model, "head"):
        raise TypeError("Matched single-task model must expose encoder and head modules.")
    return {
        "encoder": module_state_sha256(model.encoder),
        "head": module_state_sha256(model.head),
    }


def record_order_sha256(record_keys: Iterable[tuple[str, str]]) -> str:
    """Hash an ordered sequence of source-scoped record IDs without storing text."""
    digest = hashlib.sha256()
    for source, record_id in record_keys:
        digest.update(
            json.dumps([str(source), str(record_id)], ensure_ascii=False, separators=(",", ":"))
            .encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()
