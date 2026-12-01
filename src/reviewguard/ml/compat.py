"""Runtime workarounds for third-party model code.

DeBERTa-v2/v3 builds integer relative-position indices and gathers attention
scores with expanded (stride-0) index tensors. On Apple MPS this path
intermittently produces out-of-range indices (observed: ``gather: index 15625
is out of bounds`` and ``index -1``), which either crashes or silently corrupts
attention. The patch below computes the integer index pipeline on CPU and
passes contiguous indices to ``gather``. Numerics are unchanged on CPU/CUDA;
only DeBERTa-v2 is affected, other encoders never touch this module.

Note (2026-11-26/27): smoke tests run while another training job shared the GPU
gave run-to-run variation for mDeBERTa (and a corrupted XLM-R epoch). With the GPU
to itself and this patch, mDeBERTa, mBERT and XLM-R all matched CPU within 4e-5,
identically across three runs (reports/extra-systems/mps_encoder_stability.json).
Never share the MPS device between jobs.
"""

from __future__ import annotations

import types

import torch

_PATCHED = False


def patch_deberta_v2_for_mps() -> None:
    global _PATCHED
    if _PATCHED:
        return
    try:
        from transformers.models.deberta_v2 import modeling_deberta_v2 as deberta
    except Exception:  # pragma: no cover - transformers layout changed
        return

    original_build = deberta.build_relative_position
    make_log_bucket_position = deberta.make_log_bucket_position

    def build_relative_position(query_layer, key_layer, bucket_size: int = -1, max_position: int = -1):
        device = query_layer.device
        if device.type != "mps":
            return original_build(query_layer, key_layer, bucket_size=bucket_size, max_position=max_position)
        query_size = query_layer.size(-2)
        key_size = key_layer.size(-2)
        q_ids = torch.arange(query_size, dtype=torch.long)
        k_ids = torch.arange(key_size, dtype=torch.long)
        rel_pos_ids = q_ids[:, None] - k_ids[None, :]
        if bucket_size > 0 and max_position > 0:
            rel_pos_ids = make_log_bucket_position(rel_pos_ids, bucket_size, max_position)
        rel_pos_ids = rel_pos_ids.to(torch.long)[:query_size, :].unsqueeze(0)
        return rel_pos_ids.to(device)

    class _TorchProxy(types.ModuleType):
        def __getattr__(self, name):
            return getattr(torch, name)

    proxy = _TorchProxy("torch")

    def clamp(input, *args, **kwargs):
        if input.device.type == "mps" and not input.is_floating_point():
            return torch.clamp(input.cpu(), *args, **kwargs).to(input.device)
        return torch.clamp(input, *args, **kwargs)

    def gather(input, dim, index, **kwargs):
        if input.device.type == "mps":
            index = index.contiguous()
        return torch.gather(input, dim, index, **kwargs)

    proxy.clamp = clamp
    proxy.gather = gather
    deberta.build_relative_position = build_relative_position
    deberta.torch = proxy
    _PATCHED = True
