# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    _select_candidate_blocks_fallback,
    select_candidate_blocks,
    select_candidate_blocks_triton,
    supports_fused_candidate_blocks,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(90)),
    reason="needs an SM90+ GPU",
)

DEVICE = "cuda"
BLOCK = 8


def _sorted_rows(x: torch.Tensor) -> torch.Tensor:
    return x.sort(dim=-1).values


@pytest.mark.parametrize("width,topk", [(21, 32), (1021, 16), (32781, 2048)])
def test_fused_candidate_blocks_match_fallback_prefill_bounds(width: int, topk: int):
    row_repeat = 2
    starts = torch.tensor(
        [0, max(1, width // 7), max(1, width // 5)], device=DEVICE, dtype=torch.int32
    )
    ends = torch.tensor(
        [0, max(1, width // 2 + 3), width], device=DEVICE, dtype=torch.int32
    )
    rows = starts.numel() * row_repeat
    logits = torch.arange(width, device=DEVICE, dtype=torch.float32).repeat(rows, 1)
    for row in range(rows):
        start = int(starts[row // row_repeat])
        end = int(ends[row // row_repeat])
        logits[row, :start] = -torch.inf
        logits[row, end:] = -torch.inf
        if end - start > BLOCK:
            dead = start + BLOCK
            logits[row, dead : min(dead + BLOCK, end)] = -torch.inf
        if end > start:
            newest = (end - start - 1) // BLOCK
            newest_start = start + newest * BLOCK
            logits[row, newest_start : min(newest_start + BLOCK, end)] = -1000.0 - row
        logits[row] += row * width
    expected = torch.full((rows, topk), -7, device=DEVICE, dtype=torch.int32)
    actual = expected.clone()
    dispatched = expected.clone()
    assert supports_fused_candidate_blocks(
        logits,
        starts,
        ends,
        topk,
        BLOCK,
        actual,
        row_repeat=row_repeat,
        score_dtype=torch.float32,
    )
    _select_candidate_blocks_fallback(
        logits,
        starts,
        ends,
        topk,
        BLOCK,
        expected,
        row_repeat=row_repeat,
        score_dtype=torch.float32,
    )
    select_candidate_blocks_triton(
        logits,
        starts,
        ends,
        topk,
        BLOCK,
        actual,
        row_repeat=row_repeat,
    )
    select_candidate_blocks(
        logits,
        starts,
        ends,
        topk,
        BLOCK,
        dispatched,
        row_repeat=row_repeat,
        score_dtype=torch.float32,
    )
    torch.accelerator.synchronize()
    torch.testing.assert_close(_sorted_rows(actual), _sorted_rows(expected))
    torch.testing.assert_close(_sorted_rows(dispatched), _sorted_rows(actual))


def test_fused_candidate_blocks_preserve_nan_and_newest_block():
    width, topk = 32781, 2048
    rows = 2
    logits = torch.arange(width, device=DEVICE, dtype=torch.float32).repeat(rows, 1)
    ends = torch.tensor([width, width - 13], device=DEVICE, dtype=torch.int32)
    nan_block = 3
    for row in range(rows):
        end = int(ends[row])
        logits[row, end:] = -torch.inf
        logits[row, nan_block * BLOCK : (nan_block + 1) * BLOCK] = torch.nan
        dead = 9 * BLOCK
        logits[row, dead : dead + BLOCK] = -torch.inf
        newest = (end - 1) // BLOCK
        newest_start = newest * BLOCK
        logits[row, newest_start:end] = -1000.0 - row
    expected = torch.full((rows, topk), -1, device=DEVICE, dtype=torch.int32)
    actual = expected.clone()
    _select_candidate_blocks_fallback(
        logits,
        None,
        ends,
        topk,
        BLOCK,
        expected,
        score_dtype=torch.float32,
    )
    assert supports_fused_candidate_blocks(
        logits,
        None,
        ends,
        topk,
        BLOCK,
        actual,
        score_dtype=torch.float32,
    )
    select_candidate_blocks_triton(logits, None, ends, topk, BLOCK, actual)
    torch.accelerator.synchronize()
    torch.testing.assert_close(_sorted_rows(actual), _sorted_rows(expected))
    for row in range(rows):
        newest = (int(ends[row]) - 1) // BLOCK
        got = actual[row]
        assert int((got == newest).sum()) == 1
        assert int((got == nan_block).sum()) == 1
