"""Run with TRITON_INTERPRET=1 to exercise the reduction on a CPU."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="requires Triton's CPU interpreter",
)


def test_sum_accumulates_strided_fp16_values_as_fp32():
    from triton_kernels.reduction import _sum_fp32

    storage = torch.full((2060,), 64, dtype=torch.float16)
    storage[1::2] = -32
    x = storage[::2]
    result = _sum_fp32(x)
    assert result.dtype == torch.float32
    assert result.item() > torch.finfo(torch.float16).max
    torch.testing.assert_close(result, x.sum(dtype=torch.float32))
