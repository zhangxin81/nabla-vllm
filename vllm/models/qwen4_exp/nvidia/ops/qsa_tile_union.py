# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 tile-union sparse attention for Qwen4Exp QSA prefill.

Adjacent prefill rows of one request select mostly the same 4-token blocks, so
the eight rows of a tile can share one walk over the union of their selections
instead of eight walks over 2051 entries each (SGLang #55528). A call builds
its unions from the packed selection buffer without a host sync:

0. `_wide_kernel` counts the tiles whose neighbouring rows share almost no
   block. At least half of them means independent selections, and the call
   takes the per-row split-K kernel instead; both engines are exact.
1. `_scatter_kernel` ORs every entry into its tile's row of a persistent
   all-zero bitmap (bit `row_in_tile * 4 + pos % 4` of word `pos // 4`).
2. `_compact_kernel` turns the bitmap row into the ascending union of blocks
   plus 32-bit (row, token) membership words, and re-zeroes the row. A union
   over more blocks than `MAX_UNION_BLOCKS` marks its tile per-row.
3. `_attn_kernel` streams the union of one (tile, KV head) with a
   membership-masked online softmax, reading the paged K/V cache in place.

The split-K kernel (and its merge) carry a gate on a mode per row that
`_compact_kernel` sets for the rows of union-served tiles, so exactly one
engine writes each output row. The scratch is reserved once per device from
the scheduler bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

from .qsa import _is_sm90, _maybe_dequant, _qsa_sparse_paged_splitk

G = 8  # query rows per tile
BLK = 4  # tokens per union block (the indexer's compress ratio)
SCAT_CH = 512  # selection entries per scatter program
COMPACT_MANY = (1024, 4)  # (words per step, warps) with at least a tile per SM
COMPACT_FEW = (4096, 8)  # fewer tiles: a shorter serial scan per tile
# A tile whose adjacent sampled rows share less than 1 / WIDE_OVERLAP_INV of
# their blocks is wide; real prefill indices leave fewer than 3% of the tiles
# wide, independent random selections most of them.
WIDE_OVERLAP_INV = 7
# Whole-step H100 A/B on the TP4 split (6 query heads per KV head), eager: an
# eager prefill step is host-bound below about 5K rows, where the union
# engine's extra launches cost more wall time than its GPU saving returns.
# From these row counts the step is GPU-bound and the saving reaches the wall.
MIN_ROWS = {torch.bfloat16: 5120, torch.float8_e4m3fn: 6144}
# A tile's union grows with the positions of its rows (about 2.5x a row's
# blocks at 16k tokens). Past these block counts the per-row kernel, which
# reads each row's blocks once, is the faster one; its crossover is lower on
# an fp8 cache, where it reads half the bytes.
MAX_UNION_BLOCKS = {torch.bfloat16: 1400, torch.float8_e4m3fn: 1200}
# Query heads per KV head: a tile's accumulator has 8 * heads rows, and 12
# heads spill it (2.5x slower than the per-row kernel on H100).
MAX_GROUP_SIZE = 8
SIDE_STREAM_MIN_ROWS = 2048  # below this the per-row gate runs inline
MAX_CONTEXT_TOKENS = 262144
WIDE_BLOCKS = 2**30  # union size recorded for a tile the per-row kernel writes
LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class TileUnionScratch:
    """Fixed buffers of one device; `bitmap` and `counter` are zero between calls."""

    bitmap: torch.Tensor  # int32 [max_tiles * nb]
    uid: torch.Tensor  # int32 [max_tiles * ucap]: first token of a union block
    umask: torch.Tensor  # int32 [max_tiles * ucap]: (row, token) membership
    ucnt: torch.Tensor  # int32 [max_tiles]
    tinfo: torch.Tensor  # int32 [2 * max_tiles]: (request, first row) per tile
    counter: torch.Tensor  # int32 [2 + max_tokens]: wide tiles, tiles, a mode per row
    side_stream: torch.cuda.Stream
    row_mode: torch.Tensor  # int32 [max_tokens]: 1 where the union engine writes
    max_tokens: int
    max_requests: int
    max_context_tokens: int
    nb: int
    ucap: int
    max_tiles: int


_SCRATCH: dict[int, TileUnionScratch] = {}


def reserve_tile_union_scratch(
    device: torch.device,
    *,
    max_tokens: int,
    max_requests: int,
    max_context_tokens: int,
    selection_width: int,
) -> TileUnionScratch:
    """Allocate, once per device and growing only, the tile-union buffers.

    `max_tokens` / `max_requests` are the scheduler's batch bounds and
    `max_context_tokens` the model length; calls beyond them keep the per-row
    kernel.
    """
    device = torch.device(device)
    if device.index is None:
        # `tile_union_eligible` looks the buffers up by `q.device.index`.
        device = torch.device("cuda", torch.accelerator.current_device_index())
    max_context_tokens = min(max_context_tokens, MAX_CONTEXT_TOKENS)
    cached = _SCRATCH.get(device.index)
    if (
        cached is not None
        and cached.max_tokens >= max_tokens
        and cached.max_requests >= max_requests
        and cached.max_context_tokens >= max_context_tokens
    ):
        return cached
    # Each request adds at most one partial tile.
    max_tiles = cdiv(max_tokens, G) + min(max_requests, max_tokens)
    nb = cdiv(max_context_tokens, BLK)
    ucap = min(nb, G * selection_width)
    i32 = dict(dtype=torch.int32, device=device)
    counter = torch.zeros(2 + max_tokens, **i32)
    scratch = TileUnionScratch(
        bitmap=torch.zeros(max_tiles * nb, **i32),
        uid=torch.empty(max_tiles * ucap, **i32),
        umask=torch.empty(max_tiles * ucap, **i32),
        ucnt=torch.empty(max_tiles, **i32),
        tinfo=torch.empty(2 * max_tiles, **i32),
        counter=counter,
        side_stream=torch.cuda.Stream(device),
        row_mode=counter[2:],
        max_tokens=max_tokens,
        max_requests=max_requests,
        max_context_tokens=max_context_tokens,
        nb=nb,
        ucap=ucap,
        max_tiles=max_tiles,
    )
    _SCRATCH[device.index] = scratch
    return scratch


def tile_union_supported(num_query_heads: int, num_kv_heads: int) -> bool:
    """Whether the union engine serves any call of this query/KV head split."""
    return num_query_heads <= MAX_GROUP_SIZE * num_kv_heads


def tile_union_eligible(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    use_prefill_config: bool,
    valid_counts: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    max_seq_len: int,
) -> bool:
    """Whether `qsa_tile_union_attention` serves this call."""
    if query_start_loc is None or seq_lens is None:
        return False
    if not _is_sm90() or not use_prefill_config or valid_counts is not None:
        return False
    if k_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return False
    if not tile_union_supported(q.shape[1], k_cache.shape[2]):
        return False
    if q.shape[0] < MIN_ROWS[k_cache.dtype]:
        return False
    if indices.shape[1] - 1 < 16:
        return False
    scratch = _SCRATCH.get(q.device.index)
    return (
        scratch is not None
        and q.shape[0] <= scratch.max_tokens
        and seq_lens.shape[0] <= scratch.max_requests
        and max_seq_len <= scratch.max_context_tokens
    )


@triton.jit
def _locate(cu_q_ptr, n_req, x, G: tl.constexpr, BY_TILE: tl.constexpr):
    """(request, first tile of the request) owning ragged tile `x` or row `x`."""
    CH: tl.constexpr = 16
    b = x * 0
    off = x * 0
    carry = x * 0
    for c0 in range(0, n_req, CH):
        i = c0 + tl.arange(0, CH)
        m = i < n_req
        s = tl.load(cu_q_ptr + i, mask=m, other=0)
        e = tl.load(cu_q_ptr + i + 1, mask=m, other=0)
        nt = tl.where(m, (e - s + G - 1) // G, 0)
        before = m & (carry + tl.cumsum(nt, axis=0) <= x) if BY_TILE else m & (e <= x)
        b += tl.sum(before.to(tl.int32), axis=0)
        off += tl.sum(tl.where(before, nt, 0), axis=0)
        carry += tl.sum(nt, axis=0)
    return b, off


@triton.jit(do_not_specialize=["n_req"])
def _wide_kernel(
    idx_ptr,
    cu_q_ptr,
    cnt_ptr,
    n_req,
    stride_idx_row,
    TOPK: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    CH: tl.constexpr,
    MIN_OVERLAP_INV: tl.constexpr,
):
    # Counts the tiles whose adjacent sampled rows (j0 / j0 + 1 and j0 + 4 /
    # j0 + 5) share less than 1 / MIN_OVERLAP_INV of their blocks. Program 0
    # also records the call's tile count in cnt_ptr[1].
    tile = tl.program_id(0)
    b, toff = _locate(cu_q_ptr, n_req, tile, G, True)
    if tile == 0:
        n_tiles = tile * 0
        for c0 in range(0, n_req, CH):
            i = c0 + tl.arange(0, CH)
            m = i < n_req
            s = tl.load(cu_q_ptr + i, mask=m, other=0)
            e = tl.load(cu_q_ptr + i + 1, mask=m, other=0)
            n_tiles += tl.sum(tl.where(m, (e - s + G - 1) // G, 0), axis=0)
        tl.store(cnt_ptr + 1, n_tiles)
    if b >= n_req:
        return
    q0 = tl.load(cu_q_ptr + b)
    q_len = tl.load(cu_q_ptr + b + 1) - q0
    j0 = (tile - toff) * G
    last = tl.minimum(q_len - j0, G) - 1
    offs_s = tl.arange(0, S) * (TOPK // S)
    offs_c = tl.arange(0, CH)
    hit = tile * 0
    nval = tile * 0
    for pr in tl.static_range(2):
        ra = q0 + j0 + tl.minimum(4 * pr, last)
        rb = q0 + j0 + tl.minimum(4 * pr + 1, last)
        sa = tl.load(
            idx_ptr + ra.to(tl.int64) * stride_idx_row + offs_s,
            mask=offs_s < TOPK,
            other=-1,
        )
        sva = sa >= 0
        ba = tl.where(sva, sa >> 2, -7)
        eq = tl.zeros([S, CH], dtype=tl.int32)
        for c0 in range(0, TOPK, 4 * CH):
            # Every fourth entry is one per block of a row that lists each
            # block as four consecutive positions.
            e_off = c0 + 4 * offs_c
            eb = tl.load(
                idx_ptr + rb.to(tl.int64) * stride_idx_row + e_off,
                mask=e_off < TOPK,
                other=-1,
            )
            bb = tl.where(eb >= 0, eb >> 2, -9)
            eq = eq | (ba[:, None] == bb[None, :]).to(tl.int32)
        found = tl.max(eq, axis=1) != 0
        hit += tl.sum((found & sva).to(tl.int32), axis=0)
        nval += tl.sum(sva.to(tl.int32), axis=0)
    if hit * MIN_OVERLAP_INV < nval:
        tl.atomic_add(cnt_ptr, 1, sem="relaxed")


@triton.jit
def _or(a, b):
    return a | b


@triton.jit(do_not_specialize=["n_req", "nb"])
def _scatter_kernel(
    idx_ptr,
    cu_q_ptr,
    seq_lens_ptr,
    bm_ptr,
    cnt_ptr,
    n_req,
    stride_idx_row,
    stride_seq_lens,
    nb,
    TOPK: tl.constexpr,
    CH: tl.constexpr,
    NCH: tl.constexpr,
    G: tl.constexpr,
):
    # Program (row, i) ORs the entries [i * NCH * CH, (i + 1) * NCH * CH) of
    # one row into its tile's bitmap row.
    if tl.load(cnt_ptr) * 2 >= tl.load(cnt_ptr + 1):
        return
    row = tl.program_id(0)
    b, toff = _locate(cu_q_ptr, n_req, row, G, False)
    q0 = tl.load(cu_q_ptr + b)
    q_len = tl.load(cu_q_ptr + b + 1) - q0
    j = row - q0
    # Entries past the row's position are dropped: _compact_kernel clears only
    # the tile's causal range, so such a bit would survive into the next call.
    pos = tl.load(seq_lens_ptr + b * stride_seq_lens) - q_len + j
    tile = toff + j // G
    rbit = (j % G) * 4
    bm_row = bm_ptr + tile.to(tl.int64) * nb
    for c in tl.static_range(NCH):
        offs = (tl.program_id(1) * NCH + c) * CH + tl.arange(0, CH)
        e = tl.load(
            idx_ptr + row.to(tl.int64) * stride_idx_row + offs,
            mask=offs < TOPK,
            other=-1,
        )
        ok = (e >= 0) & (e <= pos)
        e = tl.where(ok, e, 0)
        bits = (1 << (rbit + (e & 3))).to(tl.int32)
        # Four consecutive entries of one block take one atomic with their
        # bits ORed.
        blk4 = tl.reshape(tl.where(ok, e >> 2, -1), (CH // 4, 4))
        lo = tl.min(blk4, axis=1)
        same = (lo == tl.max(blk4, axis=1)) & (lo >= 0)
        gbits = tl.reduce(tl.reshape(bits, (CH // 4, 4)), 1, _or)
        tl.atomic_or(bm_row + tl.maximum(lo, 0), gbits, mask=same, sem="relaxed")
        rest = tl.reshape(tl.reshape(ok, (CH // 4, 4)) & ~same[:, None], (CH,))
        tl.atomic_or(bm_row + (e >> 2), bits, mask=rest, sem="relaxed")


@triton.jit(do_not_specialize=["n_req", "nb", "ucap", "u_max"])
def _compact_kernel(
    bm_ptr,
    uid_ptr,
    umask_ptr,
    ucnt_ptr,
    tinfo_ptr,
    mode_ptr,
    cnt_ptr,
    o_ptr,
    cu_q_ptr,
    seq_lens_ptr,
    n_req,
    stride_seq_lens,
    stride_o_row,
    stride_o_head,
    nb,
    ucap,
    u_max,
    G: tl.constexpr,
    HQ: tl.constexpr,
    HD: tl.constexpr,
    CH: tl.constexpr,
    WIDE: tl.constexpr,
):
    # Per tile: the ascending union of blocks (first token) plus 32-bit (row,
    # token) membership words; re-zeroes the bitmap row and records the tile's
    # (request, first row). A union over more than `u_max` blocks marks the
    # tile per-row, as a per-row call does: its rows' modes stay 0.
    tile = tl.program_id(0)
    b, toff = _locate(cu_q_ptr, n_req, tile, G, True)
    if b >= n_req:
        return
    q0 = tl.load(cu_q_ptr + b)
    q_len = tl.load(cu_q_ptr + b + 1) - q0
    kv_len = tl.load(seq_lens_ptr + b * stride_seq_lens)
    j0 = (tile - toff) * G
    tl.store(tinfo_ptr + 2 * tile, b)
    tl.store(tinfo_ptr + 2 * tile + 1, j0)
    if tl.load(cnt_ptr) * 2 >= tl.load(cnt_ptr + 1):
        tl.store(ucnt_ptr + tile, WIDE)  # per-row call
        return
    p_last = kv_len - q_len + tl.minimum(q_len, j0 + G) - 1
    words = p_last // 4 + 1
    bm = bm_ptr + tile.to(tl.int64) * nb
    ub = tile.to(tl.int64) * ucap
    cnt = tile * 0
    kv_last = kv_len - 1
    for c0 in range(0, words, CH):
        offs = c0 + tl.arange(0, CH)
        w = tl.load(bm + offs, mask=offs < words, other=0)
        nz = w != 0
        pos = cnt + tl.cumsum(nz.to(tl.int32), axis=0) - 1
        tl.store(bm + offs, tl.zeros_like(w), mask=nz)
        # The request's last block may extend past its last token: shift that
        # window back by d tokens so every K / V row the attention reads lies
        # inside the request. The top d tokens of the old window are past the
        # request, so no membership bit is shifted out.
        base = offs * 4
        d = tl.minimum(tl.maximum(base + 3 - kv_last, 0), base)
        tl.store(uid_ptr + ub + pos, base - d, mask=nz)
        tl.store(umask_ptr + ub + pos, w << d, mask=nz)
        cnt += tl.sum(nz.to(tl.int32), axis=0)
    served = cnt <= u_max
    tl.store(ucnt_ptr + tile, tl.where(served, cnt, WIDE))
    rows = tl.minimum(q_len - j0, G)
    offs_r = tl.arange(0, G)
    tl.store(
        mode_ptr + q0 + j0 + offs_r,
        tl.full([G], 1, tl.int32),
        mask=(offs_r < rows) & served,
    )
    if cnt == 0:
        # No row of the tile has a key: the attention skips it and its rows
        # are 0.
        offs_e = tl.arange(0, CH)
        elems = rows * HQ * HD
        o_tile = o_ptr + (q0 + j0).to(tl.int64) * stride_o_row
        for e0 in range(0, elems, CH):
            flat = e0 + offs_e
            tl.store(
                o_tile
                + (flat // (HQ * HD)) * stride_o_row
                + ((flat // HD) % HQ) * stride_o_head
                + flat % HD,
                tl.zeros([CH], dtype=o_ptr.dtype.element_ty),
                mask=flat < elems,
            )


@triton.jit
def _union_step(
    uid_ptr,
    umask_ptr,
    ub,
    e,
    n_tok,
    b,
    block_table_ptr,
    stride_table_req,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    g,
    PAGE: tl.constexpr,
):
    # K / V element offsets and membership words of union tokens e. Entries
    # past the union have no member, but their values still enter the dot
    # product as 0 * value, so they read the request's first token: the null
    # block they would otherwise address is not guaranteed to be finite.
    e_ok = e < n_tok
    base = tl.load(uid_ptr + ub + (e >> 2), mask=e_ok, other=0)
    mem = tl.load(umask_ptr + ub + (e >> 2), mask=e_ok, other=0)
    pos = base + (e & 3)
    page = tl.load(
        block_table_ptr + b * stride_table_req + pos // PAGE, mask=e_ok, other=0
    ).to(tl.int64)
    offset = (pos % PAGE).to(tl.int64)
    first_page = tl.load(block_table_ptr + b * stride_table_req).to(tl.int64)
    page = tl.where(e_ok, page, first_page)
    offset = tl.where(e_ok, offset, offset * 0)
    k_off = page * stride_k_block + offset * stride_k_token + g * stride_k_head
    v_off = page * stride_v_block + offset * stride_v_token + g * stride_v_head
    return k_off, v_off, mem


@triton.jit(do_not_specialize=["ucap"])
def _attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    gate_ptr,
    o_ptr,
    uid_ptr,
    umask_ptr,
    ucnt_ptr,
    tinfo_ptr,
    cu_q_ptr,
    block_table_ptr,
    cnt_ptr,
    stride_q_row,
    stride_q_head,
    stride_gate_row,
    stride_gate_head,
    stride_o_row,
    stride_o_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_table_req,
    ucap,
    qk_scale,
    output_scale,
    G: tl.constexpr,
    H: tl.constexpr,
    M_PAD: tl.constexpr,
    HD: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    LAZY: tl.constexpr,
    WIDE: tl.constexpr,
):
    # Per (tile, KV head): streams the union BLOCK_N tokens at a time with a
    # membership-masked fp32 online softmax. The running max starts finite, so
    # a row without keys in a step never computes -inf - -inf.
    n_tiles = tl.load(cnt_ptr + 1)
    pid = tl.program_id(0)
    if pid >= n_tiles:
        return
    tile = n_tiles - 1 - pid  # latest tiles (widest unions) first
    g = tl.program_id(1)
    ucnt = tl.load(ucnt_ptr + tile)
    if ucnt > WIDE:
        return  # per-row call
    if ucnt == 0:
        return  # zeroed by _compact_kernel
    b = tl.load(tinfo_ptr + 2 * tile)
    j0 = tl.load(tinfo_ptr + 2 * tile + 1)
    q0 = tl.load(cu_q_ptr + b)
    q_len = tl.load(cu_q_ptr + b + 1) - q0
    offs_m = tl.arange(0, M_PAD)
    row_in_tile = offs_m // H
    tok = j0 + row_in_tile
    tok_ok = (row_in_tile < G) & (tok < q_len)
    head = g * H + offs_m % H
    offs_d = tl.arange(0, HD)
    row_q = (q0 + tok).to(tl.int64) * stride_q_row + head * stride_q_head
    q = tl.load(
        q_ptr + row_q[:, None] + offs_d[None, :], mask=tok_ok[:, None], other=0.0
    )
    row_gate = (q0 + tok).to(tl.int64) * stride_gate_row + head * stride_gate_head
    gate = tl.load(
        gate_ptr + row_gate[:, None] + offs_d[None, :],
        mask=tok_ok[:, None],
        other=0.0,
    )
    tsh = tl.minimum(row_in_tile, G - 1) * 4
    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.full((M_PAD,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((M_PAD,), dtype=tl.float32)
    acc = tl.zeros((M_PAD, HD), dtype=tl.float32)
    ub = tile.to(tl.int64) * ucap
    n_tok = ucnt * 4
    # The index chain (union entry -> block -> position -> K / V row) runs one
    # step ahead by hand so Triton pipelines the K / V gathers.
    k_off_n, v_off_n, mem_n = _union_step(
        uid_ptr, umask_ptr, ub, offs_n, n_tok, b, block_table_ptr, stride_table_req,
        stride_k_block, stride_k_token, stride_k_head, stride_v_block, stride_v_token,
        stride_v_head, g, PAGE,
    )  # fmt: skip
    for start in tl.range(0, n_tok, BLOCK_N, num_stages=NUM_STAGES):
        k_off = k_off_n
        v_off = v_off_n
        mem = mem_n
        k_off_n, v_off_n, mem_n = _union_step(
            uid_ptr, umask_ptr, ub, start + BLOCK_N + offs_n, n_tok, b,
            block_table_ptr, stride_table_req, stride_k_block, stride_k_token,
            stride_k_head, stride_v_block, stride_v_token, stride_v_head, g, PAGE,
        )  # fmt: skip
        keys = _maybe_dequant(
            tl.load(k_cache_ptr + k_off[:, None] + offs_d[None, :])
        ).to(q.dtype)
        values = _maybe_dequant(tl.load(v_cache_ptr + v_off[:, None] + offs_d[None, :]))
        # Scale before masking: -inf times a non-positive scale is NaN or
        # +inf, and the running max is only the max for a positive scale.
        s = tl.dot(q, tl.trans(keys)) * qk_scale
        memc = mem >> (offs_n & 3)
        sel = ((memc[None, :] >> tsh[:, None]) & 1) != 0
        sel = sel & tok_ok[:, None]
        s = tl.where(sel, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # Lazy rescale: the running max moves only when some row grew by more
        # than LAZY (log2 units), so p <= 2^LAZY.
        if tl.max(m_new - m_i, axis=0) > LAZY:
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha
            acc = acc * alpha[:, None]
            m_i = m_new
        p = tl.exp2(s - m_i[:, None])
        l_i = l_i + tl.sum(p, axis=1)
        acc = tl.dot(p.to(values.dtype), values, acc)
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc * (output_scale / l_safe)[:, None]
    # Preserve the split-K kernel's BF16 attention-output rounding before the
    # FP32 gate multiply.
    out = out.to(o_ptr.dtype.element_ty).to(tl.float32) * tl.sigmoid(
        gate.to(tl.float32)
    )
    tl.store(
        o_ptr
        + (q0 + tok).to(tl.int64)[:, None] * stride_o_row
        + head[:, None] * stride_o_head
        + offs_d[None, :],
        out,
        mask=tok_ok[:, None],
    )


def qsa_tile_union_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
) -> None:
    """Serve one eligible `qsa_sparse_paged_attention` call on SM90.

    `query_start_loc` / `seq_lens` are the batch's request boundaries and
    lengths after this extend; every row of `out` is written by exactly one of
    the two engines.
    """
    scratch = _SCRATCH[q.device.index]
    num_rows, num_query_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    num_requests = seq_lens.shape[0]
    selection_width = indices.shape[1] - 1
    # The host does not know the call's tile count (it is device data); the
    # grids use its upper bound and the kernels stop at the recorded count.
    tiles_ub = cdiv(num_rows, G) + num_requests - 1
    use_side = num_rows >= SIDE_STREAM_MIN_ROWS
    main = torch.cuda.current_stream()

    scratch.counter.zero_()
    _wide_kernel[(tiles_ub,)](
        indices,
        query_start_loc,
        scratch.counter,
        num_requests,
        indices.stride(0),
        TOPK=selection_width,
        G=G,
        S=16,
        CH=256,
        MIN_OVERLAP_INV=WIDE_OVERLAP_INV,
        num_warps=4,
    )
    chunks = cdiv(selection_width, SCAT_CH)
    per_program = chunks if use_side else 1
    _scatter_kernel[(num_rows, cdiv(chunks, per_program))](
        indices,
        query_start_loc,
        seq_lens,
        scratch.bitmap,
        scratch.counter,
        num_requests,
        indices.stride(0),
        seq_lens.stride(0),
        scratch.nb,
        TOPK=selection_width,
        CH=SCAT_CH,
        NCH=per_program,
        G=G,
        num_warps=4,
    )

    def per_row() -> None:
        _qsa_sparse_paged_splitk(
            q,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            True,
            out,
            output_gate_view,
            softmax_scale,
            output_scale,
            valid_counts=None,
            union_row_mode=scratch.row_mode,
        )

    compact_ch, compact_warps = (
        COMPACT_MANY if tiles_ub >= _num_sms(q.device.index) else COMPACT_FEW
    )
    _compact_kernel[(tiles_ub,)](
        scratch.bitmap,
        scratch.uid,
        scratch.umask,
        scratch.ucnt,
        scratch.tinfo,
        scratch.row_mode,
        scratch.counter,
        out,
        query_start_loc,
        seq_lens,
        num_requests,
        seq_lens.stride(0),
        out.stride(0),
        out.stride(1),
        scratch.nb,
        scratch.ucap,
        MAX_UNION_BLOCKS[k_cache.dtype],
        G=G,
        HQ=num_query_heads,
        HD=head_dim,
        CH=compact_ch,
        WIDE=WIDE_BLOCKS + 1,
        num_warps=compact_warps,
    )
    if use_side:
        # The per-row engine's programs return at once for the rows the union
        # attention writes, so the two overlap.
        scratch.side_stream.wait_stream(main)
        with torch.cuda.stream(scratch.side_stream):
            per_row()
    _attn_kernel[(tiles_ub, num_kv_heads)](
        q,
        k_cache,
        v_cache,
        output_gate_view,
        out,
        scratch.uid,
        scratch.umask,
        scratch.ucnt,
        scratch.tinfo,
        query_start_loc,
        block_table,
        scratch.counter,
        q.stride(0),
        q.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        out.stride(0),
        out.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        block_table.stride(0),
        scratch.ucap,
        softmax_scale * LOG2E,
        output_scale,
        G=G,
        H=group_size,
        M_PAD=triton.next_power_of_2(G * group_size),
        HD=head_dim,
        PAGE=k_cache.shape[1],
        BLOCK_N=32,
        NUM_STAGES=2,
        LAZY=8.0,
        WIDE=WIDE_BLOCKS,
        num_warps=4,
    )
    if use_side:
        main.wait_stream(scratch.side_stream)
    else:
        per_row()


@cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def warmup_qsa_tile_union(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
) -> int:
    """Compile every tile-union kernel variant; returns the variants warmed.

    `kv_cache` is the owner's `[blocks, kv_heads, page, 2 * head_dim]` cache;
    its dtype and strides fix the kernel specializations.
    """
    head_dim = kv_cache.shape[-1] // 2
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    cache_dtype = (
        torch.float8_e4m3fn
        if kv_cache.dtype == torch.uint8 and current_platform.has_device_capability(89)
        else key_cache.dtype
    )
    i32 = lambda: TritonWarmupTensor(torch.int32)  # noqa: E731
    bf16 = lambda: TritonWarmupTensor(torch.bfloat16)  # noqa: E731
    # The runtime row modes are `counter[2:]`: 8 bytes past a 16-byte boundary.
    row_mode = lambda: TritonWarmupTensor(torch.int32, aligned=False)  # noqa: E731
    row_stride = num_query_heads * head_dim
    nb = cdiv(MAX_CONTEXT_TOKENS, BLK)
    ucap = min(nb, G * selection_width)
    chunks = cdiv(selection_width, SCAT_CH)
    warmed = 0

    # The packed buffer's row stride: selection columns plus the count column.
    row_stride_idx = selection_width + 1
    _wide_kernel.warmup(
        i32(),
        i32(),
        i32(),
        1,
        row_stride_idx,
        TOPK=selection_width,
        G=G,
        S=16,
        CH=256,
        MIN_OVERLAP_INV=WIDE_OVERLAP_INV,
        num_warps=4,
        grid=(1,),
    )
    warmed += 1
    for nch in {1, chunks}:
        _scatter_kernel.warmup(
            i32(),
            i32(),
            i32(),
            i32(),
            i32(),
            1,
            row_stride_idx,
            1,
            nb,
            TOPK=selection_width,
            CH=SCAT_CH,
            NCH=nch,
            G=G,
            num_warps=4,
            grid=(1, 1),
        )
        warmed += 1
    for compact_ch, compact_warps in (COMPACT_MANY, COMPACT_FEW):
        _compact_kernel.warmup(
            i32(),
            i32(),
            i32(),
            i32(),
            i32(),
            row_mode(),
            i32(),
            bf16(),
            i32(),
            i32(),
            1,
            1,
            row_stride,
            head_dim,
            nb,
            ucap,
            MAX_UNION_BLOCKS[cache_dtype],
            G=G,
            HQ=num_query_heads,
            HD=head_dim,
            CH=compact_ch,
            WIDE=WIDE_BLOCKS + 1,
            num_warps=compact_warps,
            grid=(1,),
        )
        warmed += 1
    _attn_kernel.warmup(
        bf16(),
        TritonWarmupTensor(
            cache_dtype, shape=tuple(key_cache.shape), strides=tuple(key_cache.stride())
        ),
        TritonWarmupTensor(
            cache_dtype,
            shape=tuple(value_cache.shape),
            strides=tuple(value_cache.stride()),
        ),
        bf16(),
        bf16(),
        i32(),
        i32(),
        i32(),
        i32(),
        i32(),
        TritonWarmupTensor(block_table.dtype, strides=(block_table.stride(0), 1)),
        i32(),
        row_stride,
        head_dim,
        row_stride,
        head_dim,
        row_stride,
        head_dim,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        block_table.stride(0),
        ucap,
        1.0,
        1.0,
        G=G,
        H=group_size,
        M_PAD=triton.next_power_of_2(G * group_size),
        HD=head_dim,
        PAGE=key_cache.shape[1],
        BLOCK_N=32,
        NUM_STAGES=2,
        LAZY=8.0,
        WIDE=WIDE_BLOCKS,
        num_warps=4,
        grid=(1, 1),
    )
    return warmed + 1
