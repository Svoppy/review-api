from __future__ import annotations

import pytest


pytest.importorskip("torch")


def test_optimizer_step_report_fields_exposes_completed_full_schedule() -> None:
    from reviewguard.training.__main__ import _optimizer_step_report_fields

    assert _optimizer_step_report_fields(
        {"planned_optimizer_steps": 3555, "completed_optimizer_steps": 3555}
    ) == {
        "planned_optimizer_steps": 3555,
        "completed_optimizer_steps": 3555,
    }


def test_optimizer_step_report_fields_preserves_incomplete_schedule() -> None:
    from reviewguard.training.__main__ import _optimizer_step_report_fields

    assert _optimizer_step_report_fields(
        {"planned_optimizer_steps": 3555, "completed_optimizer_steps": 711}
    ) == {
        "planned_optimizer_steps": 3555,
        "completed_optimizer_steps": 711,
    }


def test_optimizer_step_report_fields_rejects_missing_fit_counts() -> None:
    from reviewguard.training.__main__ import _optimizer_step_report_fields

    with pytest.raises(KeyError, match="planned_optimizer_steps"):
        _optimizer_step_report_fields({"completed_optimizer_steps": 1})
