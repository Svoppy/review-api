from __future__ import annotations

import pytest
import torch

from reviewguard.training.multitask import _accumulation_window as multitask_window
from reviewguard.training.single_task import _accumulation_window as single_task_window


@pytest.mark.parametrize("window_for", [multitask_window, single_task_window])
@pytest.mark.parametrize(
    ("total_batches", "accumulation_steps", "expected_window_sizes"),
    [
        (4, 2, [2, 2]),  # Full windows only.
        (5, 2, [2, 2, 1]),  # A one-batch remainder window.
        (5, 3, [3, 2]),  # A multi-batch remainder window.
    ],
)
def test_accumulated_gradient_is_mean_per_actual_window(
    window_for,
    total_batches: int,
    accumulation_steps: int,
    expected_window_sizes: list[int],
) -> None:
    microbatch_gradients = [float(index + 1) for index in range(total_batches)]
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    accumulated_gradients: list[float] = []
    window_gradients: list[float] = []

    for batch_index, microbatch_gradient in enumerate(microbatch_gradients):
        window_size, should_step = window_for(
            batch_index,
            total_batches,
            accumulation_steps,
        )
        (parameter * microbatch_gradient / window_size).backward()
        window_gradients.append(microbatch_gradient)
        if should_step:
            assert parameter.grad is not None
            accumulated_gradients.append(float(parameter.grad.item()))
            expected_mean = sum(window_gradients) / len(window_gradients)
            assert accumulated_gradients[-1] == pytest.approx(expected_mean)
            assert len(window_gradients) == expected_window_sizes[len(accumulated_gradients) - 1]
            parameter.grad = None
            window_gradients = []

    assert window_gradients == []
    assert len(accumulated_gradients) == len(expected_window_sizes)


@pytest.mark.parametrize("window_for", [multitask_window, single_task_window])
@pytest.mark.parametrize(
    ("total_batches", "accumulation_steps", "expected_steps"),
    [(4, 2, 2), (5, 2, 3), (5, 3, 2), (3, 8, 1)],
)
def test_optimizer_step_count_includes_one_step_per_partial_window(
    window_for,
    total_batches: int,
    accumulation_steps: int,
    expected_steps: int,
) -> None:
    step_count = 0
    for batch_index in range(total_batches):
        _, should_step = window_for(batch_index, total_batches, accumulation_steps)
        step_count += int(should_step)

    assert step_count == expected_steps
