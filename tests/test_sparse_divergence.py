import math

import pytest
import torch

from distillkit.lossfuncs import (
    MissingProbabilityHandling,
    sparse_js_div,
    sparse_kl_div,
)


@pytest.mark.parametrize("loss_fn", [sparse_js_div, sparse_kl_div])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_student_top_k_mass_rounds_to_one(loss_fn, dtype):
    logits = torch.tensor([[[0.0, 0.0, -25.0, -25.0]]], dtype=dtype, requires_grad=True)
    loss = loss_fn(
        logits,
        torch.tensor([[[0, 1]]]),
        torch.tensor([[[0.55, 0.35]]]).log(),
        missing=MissingProbabilityHandling.SYMMETRIC_UNIFORM,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 0, 1]


@pytest.mark.parametrize(
    "loss_fn,expected",
    [(sparse_js_div, 0.75 * math.log(4 / 3)), (sparse_kl_div, math.log(2))],
)
def test_teacher_has_no_missing_mass(loss_fn, expected):
    # The teacher is uniform on the first two tokens, the student on all four.
    logits = torch.zeros(1, 1, 4, requires_grad=True)
    loss = loss_fn(
        logits,
        torch.tensor([[[0, 1]]]),
        torch.tensor([[[0.5, 0.5]]]).log(),
        missing=MissingProbabilityHandling.SYMMETRIC_UNIFORM,
    )
    loss.backward()

    assert loss.item() == pytest.approx(expected)
    assert torch.isfinite(logits.grad).all()
