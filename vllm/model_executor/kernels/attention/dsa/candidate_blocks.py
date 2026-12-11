# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import has_deep_select
from vllm.model_executor.layers.indexer_topk import (
    deep_select_topk,
    get_deep_select_stride_requirement,
    is_deep_select_supported,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up


@triton.jit
def _max_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["stride_scores", "width", "nblocks"])
def _block_scores_kernel(
    logits,
    starts,
    ends,
    scores,
    valid_blocks,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    stride_scores,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
    FULL_WIDTH: tl.constexpr,
):
    # Writes each row's valid block count; FULL_WIDTH also scores the -inf tail.
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    col_end = tl.minimum(end, width)
    num_valid = tl.cdiv(tl.maximum(col_end - start, 0), BLOCK_SIZE)
    if tl.program_id(1) == 0:
        tl.store(valid_blocks + row, num_valid)
    num_blocks = nblocks if FULL_WIDTH else num_valid
    offsets = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
    num_tiles = tl.cdiv(num_blocks, TILE)
    for tile_id in range(tl.program_id(1), num_tiles, tl.num_programs(1)):
        blocks = tile_id * TILE + tl.arange(0, TILE)
        cols = start + blocks[:, None] * BLOCK_SIZE + offsets[None, :]
        values = tl.load(
            logits + row * stride_row + cols * stride_col,
            (offsets[None, :] < BLOCK_SIZE) & (cols < col_end),
            other=-float("inf"),
        ).to(tl.float32)
        reduced = tl.reduce(values, 1, _max_with_nan)
        # Pin the newest block. DeepSelect leaves NaN rows partially written,
        # so also pin NaN blocks (torch.topk ranks NaN first too).
        pinned = (end > start) & (blocks == (end - start - 1) // BLOCK_SIZE)
        if not FULL_WIDTH:
            pinned |= reduced != reduced
        reduced = tl.where(pinned, float("inf"), reduced)
        tl.store(scores + row * stride_scores + blocks, reduced, blocks < num_blocks)


@triton.jit(do_not_specialize=["k"])
def _store_candidates_kernel(
    values,
    indices,
    output,
    out_stride_row,
    out_stride_col,
    k,
    OUT_K: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    value = tl.load(values + row * k + cols, cols < k, other=-float("inf"))
    index = tl.load(indices + row * k + cols, cols < k, other=-1)
    # NaN scores can occur during warmup; only -inf denotes padding.
    tl.store(
        output + row * out_stride_row + cols * out_stride_col,
        tl.where(value != -float("inf"), index, -1),
        cols < OUT_K,
    )


@triton.jit
def _radix_select_candidate_ids(
    ordered,
    blocks,
    output,
    out_stride_row,
    row,
    K: tl.constexpr,
):
    """Write the ids of the top-k ordered keys, -1 padding the remainder."""
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    rank = K
    for shift in tl.static_range(24, -1, -8):
        digit = ((ordered >> shift) & 255).to(tl.int32)
        # Two shifts: a 32-bit shift count is undefined; round one has no bits above.
        active = ((ordered >> shift) >> 8) == ((prefix >> shift) >> 8)
        hist = tl.histogram(digit, 256, mask=active)
        above = tl.cumsum(hist, axis=0, reverse=True) - hist
        bucket = tl.max(tl.where(above + hist >= rank, bins, -1), axis=0)
        rank -= tl.sum(tl.where(bins == bucket, above, 0), axis=0)
        prefix |= bucket.to(tl.uint32) << shift
    equal = ordered == prefix
    equal_rank = tl.cumsum(equal.to(tl.int32), axis=0)
    keep = (ordered > prefix) | (equal & (equal_rank <= rank))
    picked = keep & (ordered != 0)
    count = tl.cumsum(picked.to(tl.int32), axis=0)
    total = tl.sum(picked.to(tl.int32), axis=0)
    tl.store(output + row * out_stride_row + count - 1, blocks, picked)
    tl.store(
        output + row * out_stride_row + blocks,
        -1,
        (blocks >= total) & (blocks < K),
    )


@triton.jit
def _ordered_candidate_keys(maxima, has_nan):
    bits = maxima.to(tl.uint32, bitcast=True)
    ordered = tl.where(bits & 0x80000000 != 0, ~bits, bits | 0x80000000)
    return tl.where(has_nan, 0xFFFFFFFF, tl.where(maxima != -float("inf"), ordered, 0))


@triton.jit(do_not_specialize=["width", "nblocks"])
def _reduce_candidate_keys_kernel(
    logits,
    starts,
    ends,
    keys,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    stride_keys,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    col_end = tl.minimum(end, width)
    blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
    cols = start + blocks[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    values = tl.load(
        logits + row * stride_row + cols * stride_col,
        cols < col_end,
        other=-float("inf"),
    ).to(tl.float32)
    reduced = tl.reduce(values, 1, _max_with_nan)
    pinned = (end > start) & (blocks == (end - start - 1) // BLOCK_SIZE)
    reduced = tl.where(pinned, float("inf"), reduced)
    tl.store(
        keys + row * stride_keys + blocks,
        _ordered_candidate_keys(reduced, reduced != reduced),
        blocks < nblocks,
    )


@triton.jit(do_not_specialize=["nblocks"])
def _select_reduced_candidate_keys_kernel(
    keys,
    output,
    stride_out,
    nblocks,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blocks = tl.arange(0, TILE)
    ordered = tl.load(keys + row * nblocks + blocks, blocks < nblocks, other=0)
    _radix_select_candidate_ids(ordered, blocks, output, stride_out, row, K)


@triton.jit(do_not_specialize=["width", "nblocks"])
def _select_candidate_blocks_kernel(
    logits,
    starts,
    ends,
    output,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    stride_out,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    SELECT_ALL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    col_end = tl.minimum(end, width)
    blocks = tl.arange(0, TILE)
    cols = start + blocks[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    values = tl.load(
        logits + row * stride_row + cols * stride_col,
        cols < col_end,
        other=-float("inf"),
    ).to(tl.float32)
    reduced = tl.reduce(values, 1, _max_with_nan)
    pinned = (end > start) & (blocks == (end - start - 1) // BLOCK_SIZE)
    reduced = tl.where(pinned, float("inf"), reduced)
    if SELECT_ALL:
        valid = blocks < nblocks
        valid &= reduced != -float("inf")
        count = tl.cumsum(valid.to(tl.int32), axis=0)
        total = tl.sum(valid.to(tl.int32), axis=0)
        dest = tl.where(valid, count - 1, total + blocks - count)
        tl.store(
            output + row * stride_out + dest,
            tl.where(valid, blocks, -1),
            blocks < K,
        )
        return
    ordered = _ordered_candidate_keys(reduced, reduced != reduced)
    _radix_select_candidate_ids(ordered, blocks, output, stride_out, row, K)


def supports_fused_candidate_blocks(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    out: torch.Tensor,
    *,
    row_repeat: int = 1,
    score_dtype: torch.dtype | None = None,
) -> bool:
    """Whether the Triton fused candidate selector can replace score+topk."""
    if not (
        logits.is_cuda
        and current_platform.is_cuda()
        and current_platform.has_device_capability(90)
        and not current_platform.is_rocm()
    ):
        return False
    if has_deep_select():
        return False
    if (
        logits.ndim != 2
        or logits.stride(1) != 1
        or logits.dtype not in (torch.float32, torch.bfloat16)
        or out.dtype != torch.int32
        or out.ndim != 2
        or out.shape[0] < logits.shape[0]
        or out.shape[1] < topk_blocks
        or out.stride(1) != 1
        or topk_blocks <= 0
        or row_repeat <= 0
        or block_size not in (8, 16)
    ):
        return False
    score_dtype = score_dtype or logits.dtype
    if score_dtype != torch.float32:
        return False
    _, width = logits.shape
    nblocks = triton.cdiv(width, block_size)
    if nblocks == 0 or nblocks > 16384:
        return False
    if nblocks > 4096 and topk_blocks != 2048:
        return False
    if row_ks is not None and (
        row_ks.device != logits.device
        or row_ks.dtype not in (torch.int32, torch.int64)
        or row_ks.numel() * row_repeat < logits.shape[0]
    ):
        return False
    return (
        row_ke.device == logits.device
        and row_ke.dtype in (torch.int32, torch.int64)
        and row_ke.numel() * row_repeat >= logits.shape[0]
    )


def select_candidate_blocks_triton(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    out: torch.Tensor,
    row_repeat: int = 1,
) -> None:
    """Select candidate blocks without materializing the full block-score matrix."""
    assert supports_fused_candidate_blocks(
        logits,
        row_ks,
        row_ke,
        topk_blocks,
        block_size,
        out,
        row_repeat=row_repeat,
        score_dtype=torch.float32,
    )
    rows, width = logits.shape
    nblocks = triton.cdiv(width, block_size)
    if topk_blocks == 2048 and nblocks > topk_blocks:
        keys = torch.empty((rows, nblocks), device=logits.device, dtype=torch.uint32)
        _reduce_candidate_keys_kernel[(rows, triton.cdiv(nblocks, 256))](
            logits,
            row_ks,
            row_ke,
            keys,
            *logits.stride(),
            row_ks.stride(0) if row_ks is not None else 0,
            row_ke.stride(0),
            keys.stride(0),
            width,
            nblocks,
            block_size,
            row_ks is not None,
            row_repeat,
            256,
            num_warps=4,
        )
        _select_reduced_candidate_keys_kernel[(rows,)](
            keys,
            out,
            out.stride(0),
            nblocks,
            topk_blocks,
            triton.next_power_of_2(nblocks),
            num_warps=16,
        )
        return
    tile = triton.next_power_of_2(max(nblocks, topk_blocks))
    _select_candidate_blocks_kernel[(rows,)](
        logits,
        row_ks,
        row_ke,
        out,
        *logits.stride(),
        row_ks.stride(0) if row_ks is not None else 0,
        row_ke.stride(0),
        out.stride(0),
        width,
        nblocks,
        block_size,
        row_ks is not None,
        row_repeat,
        topk_blocks,
        tile,
        topk_blocks >= nblocks,
        num_warps=8,
    )


def _select_candidate_blocks_fallback(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    out: torch.Tensor,
    row_repeat: int = 1,
    score_dtype: torch.dtype | None = None,
) -> None:
    """Reference score-matrix path kept as the parity fallback."""
    rows, width = logits.shape
    nblocks = triton.cdiv(width, block_size)
    score_dtype = score_dtype or logits.dtype
    # Logits are max_model_len wide (CUDA-graph static) but rows are shorter:
    # DeepSelect stops at each row's valid block count. Order does not matter.
    use_deep_select = has_deep_select() and nblocks >= topk_blocks
    if use_deep_select:
        in_align, out_align = get_deep_select_stride_requirement()
        padded = round_up(nblocks, in_align // score_dtype.itemsize)
        scores = logits.new_empty((rows, padded), dtype=score_dtype)[:, :nblocks]
        use_deep_select = (
            out.stride(1) == 1
            and out.stride(0) * out.element_size() % out_align == 0
            and is_deep_select_supported(scores, topk_blocks)
        )
    else:
        scores = logits.new_empty((rows, nblocks), dtype=score_dtype)
    valid_blocks = torch.empty(rows, dtype=torch.int32, device=logits.device)
    _block_scores_kernel[(rows, 32)](
        logits,
        row_ks,
        row_ke,
        scores,
        valid_blocks,
        *logits.stride(),
        row_ks.stride(0) if row_ks is not None else 0,
        row_ke.stride(0),
        scores.stride(0),
        width,
        nblocks,
        block_size,
        row_ks is not None,
        row_repeat,
        TILE=128,
        FULL_WIDTH=not use_deep_select,
    )
    if use_deep_select:
        deep_select_topk(scores, topk_blocks, end=valid_blocks, output_idx=out)
        return
    # Keep the existing top-k tie behavior.
    top = scores.topk(min(topk_blocks, nblocks), dim=-1)
    _store_candidates_kernel[(rows, triton.cdiv(topk_blocks, 256))](
        top.values,
        top.indices,
        out,
        *out.stride(),
        top.values.shape[1],
        topk_blocks,
        256,
    )


@triton.jit(do_not_specialize=["width", "nblocks"])
def _candidate_flags_kernel(
    candidates,
    starts,
    flags,
    stride_row,
    stride_col,
    stride_start,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    K: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, 1024)
    for tile in range(tl.cdiv(nblocks + 1, 1024)):
        slots = tile * 1024 + offsets
        tl.store(flags + row * (nblocks + 1) + slots, 0, slots <= nblocks)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    cols = tl.arange(0, triton.next_power_of_2(K))
    block = tl.load(
        candidates + row * stride_row + cols * stride_col, cols < K, other=-1
    ).to(tl.int64)
    # Preserve the packed-column clamp for candidates beyond the logits width.
    block = tl.where(start + block * BLOCK_SIZE >= width, nblocks, block)
    tl.debug_barrier()
    tl.store(flags + row * (nblocks + 1) + block, 1, (cols < K) & (block >= 0))


@triton.jit(do_not_specialize=["width", "nblocks"])
def _mask_candidates_kernel(
    logits,
    starts,
    ends,
    flags,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    valid = (cols >= start) & (cols < end) & (cols < width)
    block = (cols - start) // BLOCK_SIZE
    keep = tl.load(flags + row * (nblocks + 1) + block, valid, other=0)
    edge = tl.load(flags + row * (nblocks + 1) + nblocks)
    keep = (keep != 0) | ((cols == width - 1) & (edge != 0))
    tl.store(
        logits + row * stride_row + cols * stride_col,
        -float("inf"),
        (cols < width) & ~(valid & keep),
    )


def select_candidate_blocks(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    out: torch.Tensor,
    row_repeat: int = 1,
    score_dtype: torch.dtype | None = None,
) -> None:
    """Select local block IDs by maximum score, pinning each row's newest block.

    Row bounds are in packed column space; absent starts mean zero.
    Decode rows share bounds in groups of `row_repeat`. Output is -1 padded.
    """
    assert logits.is_cuda
    rows, width = logits.shape
    if not rows:
        return
    if not width:
        out.fill_(-1)
        return
    if supports_fused_candidate_blocks(
        logits,
        row_ks,
        row_ke,
        topk_blocks,
        block_size,
        out,
        row_repeat=row_repeat,
        score_dtype=score_dtype,
    ):
        select_candidate_blocks_triton(
            logits,
            row_ks,
            row_ke,
            topk_blocks,
            block_size,
            out,
            row_repeat,
        )
        return
    _select_candidate_blocks_fallback(
        logits,
        row_ks,
        row_ke,
        topk_blocks,
        block_size,
        out,
        row_repeat=row_repeat,
        score_dtype=score_dtype,
    )


def apply_candidate_mask(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    row_repeat: int = 1,
) -> None:
    """Mask packed logits outside causal bounds and request-local candidates."""
    assert logits.is_cuda
    rows, width = logits.shape
    if not rows or not width:
        return
    nblocks = triton.cdiv(width, block_size)
    flags = torch.empty((rows, nblocks + 1), device=logits.device, dtype=torch.uint8)
    start_stride = row_ks.stride(0) if row_ks is not None else 0
    _candidate_flags_kernel[(rows,)](
        candidate_blocks,
        row_ks,
        flags,
        *candidate_blocks.stride(),
        start_stride,
        width,
        nblocks,
        block_size,
        candidate_blocks.shape[1],
        row_ks is not None,
        row_repeat,
    )
    _mask_candidates_kernel[(rows, triton.cdiv(width, 1024))](
        logits,
        row_ks,
        row_ke,
        flags,
        *logits.stride(),
        start_stride,
        row_ke.stride(0),
        width,
        nblocks,
        block_size,
        row_ks is not None,
        row_repeat,
        1024,
    )
