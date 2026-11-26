from __future__ import annotations

from typing import Any


CHECKPOINT_SELECTION_POLICIES = frozenset({"best_validation", "last"})


def validate_checkpoint_selection_policy(policy: str) -> None:
    if policy not in CHECKPOINT_SELECTION_POLICIES:
        raise ValueError(
            "checkpoint_selection_policy must be 'best_validation' or 'last'."
        )


def select_checkpoint_state(
    policy: str,
    *,
    best_validation_state: dict[str, Any] | None,
    final_state: dict[str, Any],
) -> dict[str, Any]:
    """Return the weights selected by the configured checkpoint policy."""
    validate_checkpoint_selection_policy(policy)
    if policy == "best_validation" and best_validation_state is not None:
        return best_validation_state
    return final_state


def should_stop_for_early_stopping(
    policy: str,
    *,
    has_validation: bool,
    patience: int | None,
    epochs_without_improvement: int,
) -> bool:
    """Only best-validation selection lets validation control training length."""
    validate_checkpoint_selection_policy(policy)
    return (
        policy == "best_validation"
        and has_validation
        and patience is not None
        and epochs_without_improvement >= patience
    )
