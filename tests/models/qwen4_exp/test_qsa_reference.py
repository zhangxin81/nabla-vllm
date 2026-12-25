# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.models.qwen4_exp.common import qsa_indexer as qsa_common
from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSAIndexerMetadataBuilder,
    qsa_kv_cache_dtype,
)
from vllm.models.qwen4_exp.nvidia import (
    model as _qwen4_exp_model,  # noqa: F401
)
from vllm.models.qwen4_exp.nvidia import qsa_indexer
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8 as qsa_fp8_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_tile_union
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import clear_layer_kv_caches

from ...utils import create_new_process_for_each_test

requires_qsa_kernels = pytest.mark.skipif(
    not current_platform.is_cuda() or not HAS_TRITON,
    reason="QSA kernels require CUDA and Triton",
)
requires_qsa_metadata_kernels = pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not HAS_TRITON,
    reason="QSA metadata kernels require CUDA or ROCm and Triton",
)


_HISPARSE_KV_TRANSFER_CONFIG = {
    "kv_connector": "HiSparseConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"host_pool_gib": 1 / 64},
}
_TINY_QSA_TEXT_CONFIG = {
    "hidden_size": 256,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "indexer_n_heads": 8,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
}


@requires_qsa_kernels
def test_qsa_hisparse_starts_with_automatic_cache_layout(
    tmp_path, vllm_runner, monkeypatch
):
    from transformers import Qwen4ExpConfig

    from vllm import SamplingParams

    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config={
            **_TINY_QSA_TEXT_CONFIG,
            "vocab_size": 128,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_lowrank": 28,
            "mtp_num_hidden_layers": 0,
        },
    ).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        language_model_only=True,
        skip_tokenizer_init=True,
        load_format="dummy",
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        attention_config={"hisparse_config": {}, "indexer_kv_dtype": "bf16"},
        kv_transfer_config=_HISPARSE_KV_TRANSFER_CONFIG,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=2,
        kv_cache_memory_bytes=128 * 1024**2,
    ) as runner:
        (result,) = runner.llm.generate(
            {"prompt_token_ids": [1, 2, 3, 4]},
            SamplingParams(
                temperature=0, max_tokens=2, ignore_eos=True, detokenize=False
            ),
        )
        assert len(result.outputs[0].token_ids) == 2


@requires_qsa_kernels
def test_qsa_kv_cache_spec_ignores_language_model_only(
    tmp_path, vllm_runner, enable_pickle
):
    """A text-only decode must accept KV from a multimodal prefill."""
    from transformers import Qwen4ExpConfig

    Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "out_hidden_size": 256,
            "deepstack_visual_indexes": [],
        },
        text_config={
            **_TINY_QSA_TEXT_CONFIG,
            "vocab_size": 128,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_lowrank": 28,
            "mtp_num_hidden_layers": 0,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
                "partial_rotary_factor": 1.0,
            },
        },
    ).save_pretrained(tmp_path)
    layouts = []
    for language_model_only in (False, True):
        with vllm_runner(
            str(tmp_path),
            tokenizer_name="Qwen/Qwen3-VL-2B-Instruct",  # for the mm processor
            language_model_only=language_model_only,
            limit_mm_per_prompt={"image": 0, "video": 0},
            load_format="dummy",
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=128,
            kv_cache_memory_bytes=128 * 1024**2,
        ) as runner:
            layouts += runner.llm.collective_rpc(
                lambda worker: repr(worker.get_kv_cache_layer_configs())
            )
    assert layouts[0] == layouts[1]


def test_qsa_mtp_index_share_updates_cache_but_skips_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)
    raw_metadata = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.arange(2),
        block_table=torch.empty(0),
        query_start_loc=torch.arange(3),
        logical_positions=torch.arange(2),
    )
    compressed_metadata = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.arange(2),
        k_work_metadata=torch.empty(0),
    )
    updates = []
    selections = []
    indexer = SimpleNamespace(
        skip_topk=True,
        _metadata=lambda: (raw_metadata, compressed_metadata),
        index_n_heads=1,
        index_kv_heads=1,
        index_head_dim=1,
        indexer_dtype=torch.bfloat16,
        raw_key_cache=SimpleNamespace(
            kv_cache=torch.empty(0),
            rope_position_cache=None,
            rope_position_offset=0,
        ),
        compressed_key_cache=SimpleNamespace(kv_cache=torch.empty(0)),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(0)),
        q_layernorm=SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-6),
        k_layernorm=SimpleNamespace(weight=torch.ones(1)),
        compress_ratio=2,
    )
    attn = SimpleNamespace(
        use_fused_qsa_prepare=True,
        kv_cache=torch.empty(0, 1, 1, 2),
        kv_cache_dtype="auto",
        q_norm=SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=torch.ones(1)),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )

    monkeypatch.setattr(
        qsa_indexer,
        "qsa_prepare",
        lambda *args, **kwargs: updates.append((args, kwargs)),
    )
    monkeypatch.setattr(
        qsa_indexer_ops,
        "qsa_select_paged_decode",
        lambda *args, **kwargs: selections.append((args, kwargs)),
    )
    monkeypatch.setattr(
        qsa_indexer_ops,
        "qsa_select_paged_prefill",
        lambda *args, **kwargs: selections.append((args, kwargs)),
    )

    actual, _ = qsa_indexer.QSAIndexer.forward(
        indexer,
        torch.zeros(2, 2),
        torch.tensor([7, 8]),
        rows,
        attn=attn,
        qkv=torch.zeros(2, 4),
        slot_mapping=torch.arange(2),
        main_kv_cache=attn.kv_cache,
    )

    assert actual is rows
    assert len(updates) == 1
    assert not selections


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_lengths: torch.Tensor,
) -> torch.Tensor:
    pages = page_table.index_select(0, token_to_req.long()).long()
    keys = k_cache[pages, :, 0, :].flatten(1, 2)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys.float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    positions = torch.arange(keys.shape[1], device=q.device).unsqueeze(0)
    return logits.masked_fill(positions >= visible_lengths.unsqueeze(1), -torch.inf)


def _qsa_relative_topk_reference(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    output = torch.full(
        (logits.shape[0], topk), -1, dtype=torch.int32, device=logits.device
    )
    for row in range(logits.shape[0]):
        start = int(row_starts[row].item())
        length = int((row_ends[row] - row_starts[row]).item())
        width = min(length, topk)
        if width:
            output[row, :width] = torch.topk(
                logits[row, start : start + length], width
            ).indices.to(torch.int32)
    return output


def _expand_qsa_indices_reference(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    rows = block_indices.shape[0]
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    offsets = torch.arange(compress_ratio, device=block_indices.device)
    blocks = block_indices.long()
    expanded = blocks.unsqueeze(-1) * compress_ratio + offsets
    expanded = torch.where(
        blocks.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1)
    ).reshape(rows, block_topk * compress_ratio)
    expanded = expanded[:, :token_topk]
    expanded = torch.where(
        (expanded >= 0) & (expanded < sequence_lengths.unsqueeze(1)),
        expanded,
        torch.full_like(expanded, -1),
    )

    tail_offsets = torch.arange(compress_ratio - 1, device=block_indices.device)
    visible_tokens = query_positions + 1
    tail_start = visible_tokens // compress_ratio * compress_ratio
    tail = tail_start.unsqueeze(1) + tail_offsets.unsqueeze(0)
    tail_count = (visible_tokens - tail_start).unsqueeze(1)
    tail_valid = (tail_offsets.unsqueeze(0) < tail_count) & (
        tail < sequence_lengths.unsqueeze(1)
    )
    tail = torch.where(tail_valid, tail, torch.full_like(tail, -1))

    result = torch.cat((expanded, tail), dim=1)
    order = torch.arange(output_width, device=result.device).expand(rows, -1)
    sort_key = torch.where(result >= 0, order, order + output_width)
    return result.gather(1, torch.argsort(sort_key, dim=1, stable=True)).to(torch.int32)


def _qsa_select_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
) -> torch.Tensor:
    row_sequence_lengths = sequence_lengths.index_select(0, token_to_req.long())
    visible_blocks = torch.minimum(
        (query_positions + 1) // compress_ratio,
        row_sequence_lengths // compress_ratio,
    ).to(torch.int32)
    logits = _qsa_mqa_paged_reference(
        q,
        k_cache,
        page_table,
        token_to_req,
        visible_blocks,
    )
    starts = torch.zeros_like(visible_blocks)
    return _qsa_relative_topk_reference(
        logits,
        starts,
        visible_blocks,
        token_topk // compress_ratio,
    )


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Dense reference for QSA sparse paged attention.

    Mirrors the kernel's dequant: fp8-e4m3 K/V caches are dequantized with the
    per-tensor k_scale/v_scale host floats; bf16 caches use unit scales.
    """
    output = torch.zeros_like(q)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    for row in range(q.shape[0]):
        logical = logical_indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = token_to_req[row].long()
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = (k_cache[pages, offsets].float() * k_scale).repeat_interleave(
            repeats, dim=1
        )
        values = (v_cache[pages, offsets].float() * v_scale).repeat_interleave(
            repeats, dim=1
        )
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys)
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values).to(q.dtype)
    return output


@requires_qsa_metadata_kernels
def test_qsa_indexer_metadata_marks_cudagraph_padding_inert() -> None:
    device = torch.device("cuda")
    builder = QSAIndexerMetadataBuilder.__new__(QSAIndexerMetadataBuilder)
    builder.compress_ratio = 1
    builder.reorder_batch_threshold = 4
    builder.is_circular_buffer = False
    builder.storage_block_size = 64
    builder.token_to_req_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.logical_positions_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.visible_blocks_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.k_work_metadata_buffer = torch.empty(0, 2, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 4, 8, 12, 12], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0] * 4 + [1] * 4 + [2] * 4 + [0] * 4, device=device)
    common = SimpleNamespace(
        num_actual_tokens=16,
        num_reqs=4,
        max_query_len=4,
        max_seq_len=68,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([68, 68, 68, 0], dtype=torch.int32, device=device),
        slot_mapping=torch.tensor(list(range(12)) + [-1] * 4, device=device),
        block_table_tensor=torch.empty((4, 0), dtype=torch.int32, device=device),
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    metadata = builder.build(0, common)

    assert metadata.logical_positions.tolist() == [
        64,
        65,
        66,
        67,
        64,
        65,
        66,
        67,
        64,
        65,
        66,
        67,
        -1,
        -1,
        -1,
        -1,
    ]
    assert metadata.slot_mapping.tolist() == list(range(12)) + [-1] * 4
    assert metadata.visible_blocks.tolist() == [65, 66, 67, 68] * 3 + [0] * 4


@requires_qsa_metadata_kernels
def test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix() -> None:
    device = torch.device("cuda")
    builder = QSAIndexerMetadataBuilder.__new__(QSAIndexerMetadataBuilder)
    builder.compress_ratio = 4
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = True
    builder.kv_cache_spec = SimpleNamespace(block_size=4)
    builder.storage_block_size = 4
    builder.token_to_req_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.logical_positions_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.visible_blocks_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.k_work_metadata_buffer = torch.empty(0, 2, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 7, 13, 13], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0] * 7 + [1] * 6 + [0] * 3, device=device)
    block_table = torch.tensor([[1], [3], [2]], dtype=torch.int32, device=device)
    common = SimpleNamespace(
        num_actual_tokens=16,
        num_reqs=3,
        max_query_len=7,
        max_seq_len=11,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([9, 11, 0], dtype=torch.int32, device=device),
        slot_mapping=torch.full((16,), -1, dtype=torch.int64, device=device),
        block_table_tensor=block_table,
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    metadata = builder.build(0, common)
    expected = [
        -1,
        -1,
        -1,
        5,
        6,
        7,
        4,
        -1,
        -1,
        15,
        12,
        13,
        14,
        -1,
        -1,
        -1,
    ]

    assert metadata.slot_mapping.tolist() == expected

    # A dummy batch puts every request on the null block, which owns no ring.
    block_table.zero_()
    assert builder.build(0, common).slot_mapping.tolist() == [-1] * 16


@pytest.mark.parametrize("chunk_start", list(range(8)))
def test_qsa_circular_buffer_survives_one_speculative_step(chunk_start: int) -> None:
    """A speculative step must not overwrite the open group's committed keys.

    The step stores every row it computes, drafts included, before acceptance
    is known, while the next step still reads the earlier members of the group
    being compressed from the ring. A ring sized at the compression ratio makes
    those rows alias, so a rejected draft silently replaces a committed key.
    """
    compress_ratio = 4
    num_spec = 3
    capacity = compress_ratio * -(-(compress_ratio + num_spec) // compress_ratio)
    query_len = num_spec + 1

    slots = qsa_common.circular_qsa_slot_mapping(
        torch.tensor([[1]], dtype=torch.int32),
        torch.zeros(query_len, dtype=torch.int32),
        torch.arange(chunk_start, chunk_start + query_len),
        capacity,
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
    )

    committed = torch.arange(chunk_start - chunk_start % compress_ratio, chunk_start)
    assert set((slots % capacity).tolist()).isdisjoint((committed % capacity).tolist())


def _qsa_key_cache(
    block_size: int, compress_ratio: int, **kwargs
) -> qsa_common.QSARawKeyCache:
    return qsa_common.QSARawKeyCache(
        head_size=64,
        dtype=torch.bfloat16,
        cache_config=SimpleNamespace(block_size=block_size),
        prefix=f"raw.{block_size}.{compress_ratio}",
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={})
        ),
        compress_ratio=compress_ratio,
        **kwargs,
    )


def test_qsa_state_caches_adapt_the_unified_logical_layout() -> None:
    raw_cache = _qsa_key_cache(block_size=32, compress_ratio=4)
    compressed_cache = qsa_common.QSACompressedKeyCache(
        head_size=64,
        dtype=torch.bfloat16,
        cache_config=SimpleNamespace(block_size=32),
        prefix="compressed.bind",
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={})
        ),
        compress_ratio=4,
    )
    raw_view = torch.empty(2, 1, 8, 64, dtype=torch.bfloat16)
    compressed_view = torch.empty(2, 1, 8, 64, dtype=torch.bfloat16)

    raw_cache.bind_kv_cache(raw_view)
    compressed_cache.bind_kv_cache(compressed_view)

    assert raw_cache.kv_cache.shape == (2, 8, 1, 64)
    assert compressed_cache.kv_cache.shape == (2, 8, 1, 64)
    assert raw_cache.kv_cache.data_ptr() == raw_view.data_ptr()
    assert compressed_cache.kv_cache.data_ptr() == compressed_view.data_ptr()


def test_clearing_qsa_key_cache_releases_its_storage() -> None:
    """Profiling teardown clears `kv_cache`; no derived view may keep it alive."""
    raw_cache = _qsa_key_cache(
        block_size=32, compress_ratio=4, cache_rope_positions=True
    )
    kv = torch.zeros(2, 1, 8, raw_cache.head_size, dtype=torch.bfloat16)
    references_before_bind = torch._C._storage_Use_Count(kv.untyped_storage()._cdata)
    raw_cache.bind_kv_cache(kv)
    assert raw_cache.key_cache.shape[-1] == 64
    assert raw_cache.rope_position_cache is not None
    assert raw_cache.rope_position_cache.dtype == torch.int64

    clear_layer_kv_caches([raw_cache])

    references = torch._C._storage_Use_Count(kv.untyped_storage()._cdata)
    assert references == references_before_bind


@pytest.mark.parametrize(
    ("compress_ratio", "num_spec", "expected"),
    [(4, 0, 4), (4, 1, 8), (4, 3, 8), (4, 4, 8), (4, 5, 16), (2, 3, 8), (3, 2, 8)],
)
def test_qsa_ring_capacity_covers_one_speculative_step(
    compress_ratio: int, num_spec: int, expected: int
) -> None:
    """The power-of-two ring covers the open group and every speculative row."""
    layer_config = _qsa_key_cache(
        block_size=48, compress_ratio=compress_ratio
    ).get_kv_cache_config(SimpleNamespace(num_speculative_tokens=num_spec))
    assert layer_config.spec.block_size == expected


@requires_qsa_kernels
def test_qsa_speculative_ring_divides_hybrid_block(tmp_path, vllm_runner):
    """Sixteen speculative tokens make the raw-key ring 32 rows, so hybrid
    block sizing must override the requested 48 with a multiple of 32."""
    from transformers import Qwen4ExpConfig

    from vllm import SamplingParams

    Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config={
            **_TINY_QSA_TEXT_CONFIG,
            "vocab_size": 128,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_lowrank": 28,
            "mtp_num_hidden_layers": 0,
        },
    ).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        language_model_only=True,
        skip_tokenizer_init=True,
        load_format="dummy",
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=2,
        block_size=48,
        kv_cache_memory_bytes=128 * 1024**2,
        speculative_config={"method": "ngram", "num_speculative_tokens": 16},
    ) as runner:
        cache_config = runner.llm.llm_engine.vllm_config.cache_config
        effective_size = cache_config.effective_attention_block_size
        assert effective_size is not None and effective_size % 32 == 0
        (result,) = runner.llm.generate(
            {"prompt_token_ids": [1, 2, 3, 4]},
            SamplingParams(
                temperature=0, max_tokens=2, ignore_eos=True, detokenize=False
            ),
        )
        assert len(result.outputs[0].token_ids) == 2


def test_qsa_kv_cache_dtype_honors_skip_layers() -> None:
    """`--kv-cache-dtype-skip-layers` keeps the listed QSA layers unquantized.

    The MTP layer's own attention is the one that matters on Flash-Next: FP8
    there cuts draft acceptance at depth while the target layers stay FP8.
    """
    cache_config = SimpleNamespace(cache_dtype="fp8", kv_cache_dtype_skip_layers=["48"])
    assert qsa_kv_cache_dtype(cache_config, "mtp.layers.48.self_attn") == "auto"
    assert qsa_kv_cache_dtype(cache_config, "model.layers.47.self_attn") == "fp8"
    cache_config.kv_cache_dtype_skip_layers = []
    assert qsa_kv_cache_dtype(cache_config, "mtp.layers.48.self_attn") == "fp8"


@requires_qsa_metadata_kernels
def test_qsa_compressed_metadata_keeps_dummy_slots_inert() -> None:
    device = torch.device("cuda")
    builder = QSAIndexerMetadataBuilder.__new__(QSAIndexerMetadataBuilder)
    builder.compress_ratio = 4
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = False
    builder.storage_block_size = 16
    builder.token_to_req_buffer = torch.empty(8, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = torch.empty(8, dtype=torch.int64, device=device)
    builder.logical_positions_buffer = torch.empty(8, dtype=torch.int64, device=device)
    builder.visible_blocks_buffer = torch.empty(8, dtype=torch.int32, device=device)
    # Simulate max_num_seqs exceeding the three live requests below.
    builder.request_capacity = 8
    builder.k_work_metadata_buffer = torch.empty(4, 2, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 3, 3, 8], dtype=torch.int32, device=device)
    token_to_req = torch.tensor(
        [0, 0, 0, 2, 2, 2, 2, 2], dtype=torch.int32, device=device
    )
    common = SimpleNamespace(
        num_actual_tokens=8,
        num_reqs=3,
        max_query_len=5,
        max_seq_len=12,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([7, 0, 12], dtype=torch.int32, device=device),
        slot_mapping=torch.full((8,), -1, dtype=torch.int64, device=device),
        block_table_tensor=torch.zeros((3, 1), dtype=torch.int32, device=device),
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    metadata = builder.build(0, common)

    assert metadata.slot_mapping.tolist() == [-1] * 8
    assert metadata.visible_blocks.tolist() == [1, 1, 1, 2, 2, 2, 2, 3]
    assert metadata.k_work_metadata.tolist() == [[0, 0], [2, 0], [2, 1], [-1, -1]]


@requires_qsa_kernels
@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_unfused_cache_update_ignores_padded_qk() -> None:
    """Padded projected Q/K rows must not affect either indexer cache."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    device = torch.device("cuda")
    # Five tokens complete one compressed group and retain four keys in the ring.
    raw_metadata = SimpleNamespace(
        num_actual_tokens=5,
        slot_mapping=torch.tensor([-1, 1, 2, 3, 0], device=device),
        block_table=torch.zeros((1, 1), dtype=torch.int32, device=device),
        token_to_req=torch.zeros(5, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32, device=device),
        logical_positions=torch.arange(5, device=device),
    )
    compressed_metadata = SimpleNamespace(
        slot_mapping=torch.tensor([-1, -1, -1, 0, -1], device=device),
    )
    with torch.device(device):
        rope = get_rope(
            head_size=128,
            max_position=32,
            rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.5},
            dtype=torch.bfloat16,
        )
    raw_cache = torch.zeros((1, 4, 1, 64), dtype=torch.bfloat16, device=device)
    compressed_cache = torch.zeros((1, 2, 1, 64), dtype=torch.bfloat16, device=device)
    norm = GemmaRMSNorm(64).to(device=device, dtype=torch.bfloat16)
    indexer = SimpleNamespace(
        _metadata=lambda: (raw_metadata, compressed_metadata),
        skip_topk=True,
        index_kv_heads=1,
        index_n_heads=1,
        index_head_dim=64,
        indexer_dtype=torch.bfloat16,
        q_layernorm=norm,
        k_layernorm=norm,
        rotary_emb=rope,
        compress_ratio=4,
        raw_key_cache=SimpleNamespace(
            kv_cache=raw_cache, key_cache=raw_cache, rope_position_cache=None
        ),
        compressed_key_cache=SimpleNamespace(kv_cache=compressed_cache),
    )
    keys = torch.arange(1, 6, dtype=torch.bfloat16, device=device)[:, None].expand(
        5, 64
    )
    padded_keys = torch.full((8, 64), torch.nan, dtype=torch.bfloat16, device=device)
    padded_keys[:5].copy_(keys)
    qsa_indexer.QSAIndexer.forward(
        indexer,
        torch.cat((torch.ones_like(padded_keys), padded_keys), dim=-1),
        torch.zeros(8, dtype=torch.long, device=device),
        torch.full((5, 5), -1, dtype=torch.int32, device=device),
        attn=SimpleNamespace(use_fused_qsa_prepare=False),
    )
    torch.testing.assert_close(raw_cache[0, :, 0], keys[[4, 1, 2, 3]])
    expected_compressed = torch.zeros_like(compressed_cache)
    expected_compressed[0, 0] = 1
    torch.testing.assert_close(compressed_cache, expected_compressed)


@requires_qsa_metadata_kernels
@pytest.mark.parametrize("compress_ratio", [1, 4])
@pytest.mark.parametrize("num_reqs", [2, 3, 4, 7, 8, 9])
def test_qsa_triton_metadata_matches_pytorch(
    compress_ratio: int, num_reqs: int
) -> None:
    device = torch.device("cuda")
    num_tokens = 8
    query_start_loc = torch.tensor(
        [0, 3, *([3] * (num_reqs - 2)), 8], dtype=torch.int32, device=device
    )
    token_to_req = torch.tensor(
        [0, 0, 0, *([num_reqs - 1] * 5)],
        dtype=torch.int32,
        device=device,
    )
    block_table_rows = torch.tensor(
        [
            [4, -1, 8, -1, 12, -1],
            [1, -1, 2, -1, 3, -1],
            [7, -1, 9, -1, 11, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    block_table_storage = block_table_rows[
        torch.arange(num_reqs, device=device) % block_table_rows.shape[0]
    ]
    seq_lens = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    seq_lens[0] = 10
    seq_lens[-1] = 20
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=seq_lens,
        slot_mapping=torch.tensor(
            [0, 1, -1, 3, 4, -1, -1, -1], dtype=torch.int64, device=device
        ),
        block_table_tensor=block_table_storage[:, ::2],
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    def make_buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
        )

    max_num_work = (
        (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio
        if compress_ratio != 1
        else 0
    )
    actual_k_work = (
        torch.empty(max_num_work, 2, dtype=torch.int32, device=device)
        if max_num_work
        else None
    )
    actual_buffers = make_buffers()
    actual = qsa_common.build_qsa_metadata_triton(
        common,
        *actual_buffers,
        storage_block_size=2,
        compress_ratio=compress_ratio,
        k_work_metadata_buffer=actual_k_work,
        request_capacity=num_reqs,
    )

    expected_k_work = (
        torch.empty_like(actual_k_work) if actual_k_work is not None else None
    )
    expected_buffers = make_buffers()
    expected = qsa_common._build_qsa_metadata_torch(
        common,
        *expected_buffers,
        storage_block_size=2,
        compress_ratio=compress_ratio,
        k_work_metadata_buffer=expected_k_work,
        request_capacity=num_reqs,
    )

    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor)
    if actual_k_work is not None:
        torch.testing.assert_close(actual_k_work, expected_k_work)


@requires_qsa_metadata_kernels
def test_qsa_fused_metadata_matches_pytorch_for_large_padded_prefill() -> None:
    device = torch.device("cuda")
    num_mapped_tokens = 4096
    num_tokens = 4224
    query_start_loc = torch.tensor(
        [0, num_mapped_tokens], dtype=torch.int32, device=device
    )
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor(
            [num_mapped_tokens + 32], dtype=torch.int32, device=device
        ),
        block_table_tensor=torch.arange(256, dtype=torch.int32, device=device)[None],
        slot_mapping=torch.tensor(
            [0] * num_mapped_tokens + [-1] * (num_tokens - num_mapped_tokens),
            dtype=torch.int64,
            device=device,
        ),
        token_to_req_indices=lambda buffer: buffer.zero_(),
    )

    def make_buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
        )

    max_num_work = (num_tokens + 3) // 4
    actual_k_work = torch.empty(max_num_work, 2, dtype=torch.int32, device=device)
    expected_k_work = torch.empty_like(actual_k_work)
    actual = qsa_common.build_qsa_metadata_triton(
        common,
        *make_buffers(),
        storage_block_size=8,
        compress_ratio=4,
        k_work_metadata_buffer=actual_k_work,
    )
    expected = qsa_common._build_qsa_metadata_torch(
        common,
        *make_buffers(),
        storage_block_size=8,
        compress_ratio=4,
        k_work_metadata_buffer=expected_k_work,
    )

    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor)
    torch.testing.assert_close(actual_k_work, expected_k_work)


@requires_qsa_kernels
@create_new_process_for_each_test("spawn")
def test_qsa_sparse_attention_warmup_covers_different_cache_pools() -> None:
    """Host and resident pool sizes must reuse the warmed logical-index kernel."""
    from vllm.triton_utils import triton

    torch.manual_seed(7)
    # The packed selection's final column contains the valid count.
    q = torch.randn(3, 24, 64, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    cache = torch.randn(17, 16, 2, 128, device="cuda", dtype=q.dtype)
    block_table = torch.zeros(2, 1, device="cuda", dtype=torch.int32)
    requests = torch.tensor([0, 1, 1], device="cuda", dtype=torch.int32)
    indices = torch.full((3, 32), -1, device="cuda", dtype=torch.int32)
    indices[:, :16] = torch.arange(16, device="cuda")
    indices[:, -1] = 16
    k_cache, v_cache = cache.split(64, dim=-1)
    expected = _qsa_sparse_paged_attention_reference(
        q, k_cache, v_cache, indices[:, :-1], block_table, requests, 64**-0.5
    ) * torch.sigmoid(gate)

    qsa_ops.warmup_qsa_sparse_paged_attention(
        cache.transpose(1, 2),
        block_table,
        num_query_heads=24,
        selection_width=31,
    )

    def fail_compile(**kwargs):
        pytest.fail(f"QSA compiled after warmup: {kwargs.get('fn')}")

    # Restore Triton's compilation observer after checking the runtime calls.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(triton.knobs.runtime, "jit_post_compile_hook", fail_compile)
        for num_blocks in (16, 1, 17):
            actual = qsa_ops.qsa_sparse_paged_attention(
                q,
                k_cache[:num_blocks],
                v_cache[:num_blocks],
                indices,
                block_table,
                requests,
                use_prefill_config=True,
                output_gate=gate,
            )
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.parametrize(
    ("decode_query_len", "num_requests", "max_sequence_length"),
    [
        (1, 2, 320),
        (2, 2, 320),
        (3, 2, 320),
        (4, 2, 320),
        (4, 33, 2560),
        (4, 3, 2052),  # First request crosses from 512 to 513 visible blocks.
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_decode_selection_correctness(
    decode_query_len: int,
    num_requests: int,
    max_sequence_length: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(1)
    heads, head_dim = 4, 128
    rows = num_requests * decode_query_len
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16).to(
        dtype
    )
    page_size, pages_per_request = (4, 20) if max_sequence_length == 320 else (16, 40)
    num_pages = num_requests * pages_per_request
    cache = torch.randn(
        num_pages,
        page_size,
        1,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    ).to(dtype)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        num_requests, pages_per_request
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, device="cuda", dtype=torch.int32),
        decode_query_len,
    )
    sequence_lengths = max_sequence_length - 4 * (
        torch.arange(num_requests, device="cuda", dtype=torch.int32) % 8
    )
    query_positions = torch.cat(
        [
            torch.arange(
                length - decode_query_len,
                length,
                device="cuda",
                dtype=torch.int32,
            )
            for length in sequence_lengths.tolist()
        ]
    )
    visible_blocks = torch.minimum(
        (query_positions + 1) // 4,
        sequence_lengths.index_select(0, token_to_req.long()) // 4,
    )

    token_topk, compress_ratio = 2048, 4
    actual = torch.empty(
        (rows, token_topk // compress_ratio), device="cuda", dtype=torch.int32
    )
    qsa_indexer_ops.qsa_select_paged_decode(
        q,
        cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        actual,
    )
    expected = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )

    if dtype == torch.float8_e4m3fn:
        # fp8 logits tie at the top-k boundary more often than bf16, so index
        # identity is not stable; compare the selected value multisets.
        # SM90 wgmma accumulates fp8 in reduced precision (~3e-4 abs
        # observed); SM100 tcgen05 is exact fp32.
        rtol = atol = 1e-3 if current_platform.is_device_capability(90) else None
        logits = _qsa_mqa_paged_reference(
            q, cache, page_table, token_to_req, visible_blocks
        )
        for row in range(rows):
            selected = actual[row][actual[row] >= 0]
            wanted = expected[row][expected[row] >= 0]
            assert selected.numel() == wanted.numel()
            torch.testing.assert_close(
                logits[row, selected.long()].sort().values,
                logits[row, wanted.long()].sort().values,
                rtol=rtol,
                atol=atol,
            )
        return

    torch.testing.assert_close(actual.sort().values, expected.sort().values)


def test_qsa_deepgemm_prefill_plan_bounds_keys_and_logits() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prefill_deepgemm import (
        plan_prefill_chunks,
    )

    assert plan_prefill_chunks([10, 10, 10], [400, 400, 400], 1600 * 128) == [
        (0, 2, 0, 20),
        (2, 3, 0, 10),
    ]
    assert plan_prefill_chunks([130], [1000], 1000 * 128 + 128 * 1280 * 4) == [
        (0, 1, 0, 96),
        (0, 1, 96, 130),
    ]
    assert plan_prefill_chunks([40], [1000], 0) == [(0, 1, 0, 32), (0, 1, 32, 40)]
    assert plan_prefill_chunks([3, 0], [1280, 0], 0) == [(0, 1, 0, 3)]


@requires_qsa_kernels
@pytest.mark.parametrize("page_size", [24, 64])
def test_qsa_prefill_gather_respects_group_offset_and_short_page(page_size) -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prefill_deepgemm import (
        QSADeepGEMMPrefillPlan,
        QSAPrefillChunk,
        gather_prefill_keys,
    )

    torch.manual_seed(41)
    cache = torch.randint(0, 16, (6, page_size, 1, 128), device="cuda").to(
        torch.float8_e4m3fn
    )
    table = torch.tensor([[0, 1, 2], [5, 3, 4]], device="cuda", dtype=torch.int32)
    length = page_size + 3
    cu_keys = torch.tensor([0, 7, 7 + length], device="cuda", dtype=torch.int32)
    chunk = QSAPrefillChunk(
        row_start=1,
        row_end=2,
        req_start=1,
        req_end=2,
        num_keys=length,
        width=((length + 63) // 64) * 64,
        gather=True,
        ks=torch.tensor([0], device="cuda", dtype=torch.int32),
        ke=torch.tensor([length], device="cuda", dtype=torch.int32),
        schedule=torch.empty(0, device="cuda", dtype=torch.int32),
    )
    actual = gather_prefill_keys(
        cache, table, QSADeepGEMMPrefillPlan(cu_keys, [chunk]), chunk
    )
    expected = torch.cat((cache[5, :, 0], cache[3, :3, 0]))
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("seq_len_slack", [0, 1792])
@pytest.mark.parametrize("force_chunk", [False, True])
@pytest.mark.parametrize(
    ("query_lens", "sequence_lens"),
    [
        ([3, 33], [5120, 4224]),
        ([1030, 64], [5120, 4224]),
        ([1030, 64], [140_000, 139_264]),
    ],
    ids=["small-chunk", "large-chunk", "large-chunk-wide"],
)
def test_qsa_prefill_selection_correctness(
    monkeypatch: pytest.MonkeyPatch,
    seq_len_slack: int,
    force_chunk: bool,
    dtype: torch.dtype,
    query_lens: list[int],
    sequence_lens: list[int],
) -> None:
    # page_size=24 (does not divide the 64-aligned clipped width) and an
    # oversized page table, so the clipped logits width comes from
    # max_seq_len, not page geometry. seq_len_slack > 0 simulates the
    # spec-decode case where the bound is an over-estimate. force_chunk
    # drives the logits budget to one row per chunk. large-chunk-wide
    # covers gvr_2's streaming prefill engine on SM100.
    if force_chunk:
        monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "0")
    torch.manual_seed(2)
    rows, heads, head_dim = sum(query_lens), 4, 128
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16).to(
        dtype
    )
    pages_per_request = max(64, -(-max(sequence_lens) // (4 * 24)) + 1)
    num_pages = len(query_lens) * pages_per_request
    cache = torch.randn(
        num_pages, 24, 1, head_dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        len(query_lens), -1
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(len(query_lens), device="cuda", dtype=torch.int32),
        torch.tensor(query_lens, device="cuda"),
    )
    query_start_loc = torch.tensor(
        [0, *itertools.accumulate(query_lens)], device="cuda", dtype=torch.int32
    )
    sequence_lengths = torch.tensor(sequence_lens, device="cuda", dtype=torch.int32)
    query_positions = torch.cat(
        [
            torch.arange(length - query_len, length, device="cuda", dtype=torch.int32)
            for query_len, length in zip(
                query_lens, sequence_lengths.tolist(), strict=True
            )
        ]
    )
    token_topk, compress_ratio = 2048, 4
    visible_blocks = torch.minimum(
        (query_positions + 1) // compress_ratio,
        sequence_lengths.index_select(0, token_to_req.long()) // compress_ratio,
    )

    from vllm.models.qwen4_exp.nvidia.ops import qsa_prefill_deepgemm
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prefill_deepgemm import (
        can_use_deepgemm_prefill,
        prepare_deepgemm_prefill,
        reserve_deepgemm_prefill,
    )

    if dtype == torch.float8_e4m3fn and current_platform.is_device_capability_family(
        100
    ):
        # Fail rather than silently test the Triton fallback on SM100.
        assert can_use_deepgemm_prefill(q, cache)
    deepgemm_prefill = None
    if can_use_deepgemm_prefill(q, cache):
        # The constants are reserved once per process; size them per case.
        monkeypatch.setattr(qsa_prefill_deepgemm, "_constants", None)
        reserve_deepgemm_prefill(
            q.device, max(sequence_lens) + seq_len_slack, compress_ratio, rows
        )
        metadata = qsa_common.QSAIndexerMetadata(
            block_table=page_table,
            slot_mapping=torch.full((rows,), -1, device="cuda", dtype=torch.int64),
            seq_lens=sequence_lengths,
            query_start_loc=query_start_loc,
            token_to_req=token_to_req,
            logical_positions=query_positions,
            visible_blocks=visible_blocks,
            k_work_metadata=torch.empty((0, 2), device="cuda", dtype=torch.int32),
            num_actual_tokens=rows,
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=len(query_lens),
            num_prefill_tokens=rows,
            max_query_len=max(query_lens),
            decode_query_len=0,
            max_seq_len=sequence_lengths.max().item() + seq_len_slack,
            storage_block_size=cache.shape[1],
            compress_ratio=compress_ratio,
        )
        # seq_len_slack makes the host lengths an over-estimate, as under
        # async spec decode.
        deepgemm_prefill = prepare_deepgemm_prefill(
            metadata, query_start_loc.cpu(), sequence_lengths.cpu() + seq_len_slack
        )
        if force_chunk and query_lens == [3, 33]:
            # With no budget, each request is its own group, so the second
            # one's keys are packed from a nonzero offset; the 33-row request
            # splits at one Q tile and reuses its gathered keys.
            assert [
                (c.req_start, c.row_start, c.row_end, c.gather)
                for c in deepgemm_prefill.chunks
            ] == [(0, 0, 3, True), (1, 3, 35, True), (1, 35, 36, False)]

    actual = torch.empty(
        (rows, token_topk // compress_ratio), device="cuda", dtype=torch.int32
    )
    qsa_indexer_ops.init_gvr2(rows)
    qsa_indexer_ops.qsa_select_paged_prefill(
        q,
        cache,
        page_table,
        query_start_loc,
        visible_blocks,
        token_topk,
        compress_ratio,
        max(query_lens),
        actual,
        max_seq_len=sequence_lengths.max().item() + seq_len_slack,
        deepgemm_prefill=deepgemm_prefill,
    )
    expected = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )

    if dtype == torch.float8_e4m3fn:
        # fp8 logits tie at the top-k boundary more often than bf16, so index
        # identity is not stable; compare the selected value multisets.
        # SM90 wgmma accumulates fp8 in reduced precision (~3e-4 abs
        # observed); SM100 tcgen05 is exact fp32.
        rtol = atol = 1e-3 if current_platform.is_device_capability(90) else None
        logits = _qsa_mqa_paged_reference(
            q, cache, page_table, token_to_req, visible_blocks
        )
        for row in range(rows):
            selected = actual[row][actual[row] >= 0]
            wanted = expected[row][expected[row] >= 0]
            assert selected.numel() == wanted.numel()
            torch.testing.assert_close(
                logits[row, selected.long()].sort().values,
                logits[row, wanted.long()].sort().values,
                rtol=rtol,
                atol=atol,
            )
        return

    torch.testing.assert_close(actual.sort().values, expected.sort().values)


@requires_qsa_kernels
def test_qsa_block_expansion_correctness() -> None:
    blocks = torch.tensor([[0, -1], [1, 0]], device="cuda", dtype=torch.int32)
    query_positions = torch.tensor([5, 10], device="cuda")
    sequence_lengths = torch.tensor([6, 11], device="cuda")
    token_to_req = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    visible_blocks = torch.minimum(
        (query_positions + 1) // 4,
        sequence_lengths.index_select(0, token_to_req.long()) // 4,
    ).to(torch.int32)

    # Packed layout: one trailing column per row holds the valid-entry count
    # (never a token index). Row 0: 1 visible block + 2 tail; row 1: 2 blocks
    # + 3 tail.
    actual = torch.empty((2, 12), device="cuda", dtype=torch.int32)
    qsa_indexer_ops.expand_qsa_block_indices(
        blocks,
        query_positions,
        visible_blocks,
        compress_ratio=4,
        token_topk=8,
        out=actual,
    )
    expected = _expand_qsa_indices_reference(
        blocks,
        query_positions,
        sequence_lengths,
        compress_ratio=4,
        token_topk=8,
    )

    torch.testing.assert_close(actual[:, :11], expected)
    assert actual[:, 11].tolist() == [6, 11]


def _serve_small_calls(patch: pytest.MonkeyPatch) -> None:
    """Serve every call the union engine's tests make, whatever its size.

    The row count, the head split and the union size a call needs to take the
    union engine are H100 performance policy. The engine's correctness tests
    run it on small calls, on the 12-heads-per-KV-head split and with every
    union served.
    """
    patch.setattr(
        qsa_tile_union,
        "MIN_ROWS",
        {torch.bfloat16: 0, torch.float8_e4m3fn: 0},
    )
    patch.setattr(qsa_tile_union, "MAX_GROUP_SIZE", 12)
    patch.setattr(
        qsa_tile_union,
        "MAX_UNION_BLOCKS",
        {torch.bfloat16: 2**30, torch.float8_e4m3fn: 2**30},
    )


@pytest.fixture
def tile_union_serves_small_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_small_calls(monkeypatch)


@requires_qsa_kernels
@pytest.mark.usefixtures("tile_union_serves_small_calls")
@pytest.mark.parametrize(
    (
        "num_rows",
        "num_query_heads",
        "num_kv_heads",
        "page_size",
        "use_prefill_config",
        "num_requests",
        "fp8",
        "tile_union",
    ),
    [
        # Production page sizes from hybrid-cache block alignment: 784/800
        # at TP4 and 1568/1600 at TP1/TP2 (no-MTP / MTP num_spec=3). Head
        # splits are per-rank TP1/TP2/TP4; the largest batch runs both
        # use_prefill_config variants.
        pytest.param(1, 24, 2, 1600, True, 2, False, False, id="tp1_r1"),
        pytest.param(16, 12, 1, 1600, True, 3, False, False, id="tp2_r16"),
        pytest.param(32, 6, 1, 800, True, 5, False, False, id="tp4_r32"),
        pytest.param(128, 24, 2, 1568, True, 7, False, False, id="tp1_r128"),
        pytest.param(257, 6, 1, 800, True, 13, False, False, id="tp4_r257"),
        pytest.param(513, 6, 1, 784, True, 17, False, False, id="tp4_r513"),
        pytest.param(700, 6, 1, 800, True, 23, False, False, id="tp4_r700"),
        pytest.param(1024, 24, 2, 1600, True, 33, False, False, id="tp1_r1024"),
        pytest.param(2048, 24, 2, 1600, True, 63, False, False, id="tp1_r2048_prefill"),
        pytest.param(
            2048, 24, 2, 1600, False, 63, False, False, id="tp1_r2048_uniform"
        ),
        # fp8_e4m3 K/V caches on the TP1 head split.
        pytest.param(1, 24, 2, 1600, True, 2, True, False, id="tp1_r1_fp8"),
        pytest.param(128, 24, 2, 1568, True, 7, True, False, id="tp1_r128_fp8"),
        pytest.param(
            2048, 24, 2, 1600, True, 63, True, False, id="tp1_r2048_prefill_fp8"
        ),
        pytest.param(
            2048, 24, 2, 1600, False, 63, True, False, id="tp1_r2048_uniform_fp8"
        ),
        # The same prefill problems through the SM90 tile-union kernel, on the
        # per-rank TP4 / TP2 / TP1 head splits and with both cache dtypes.
        pytest.param(513, 6, 1, 784, True, 17, False, True, id="tp4_r513_tile_union"),
        pytest.param(
            1024, 12, 1, 1600, True, 33, False, True, id="tp2_r1024_tile_union"
        ),
        pytest.param(
            2048, 24, 2, 1600, True, 63, False, True, id="tp1_r2048_tile_union"
        ),
        pytest.param(
            2048, 24, 2, 1600, True, 63, True, True, id="tp1_r2048_tile_union_fp8"
        ),
        pytest.param(8192, 6, 1, 784, True, 4, False, True, id="tp4_r8192_tile_union"),
    ],
)
def test_qsa_sparse_paged_attention_correctness(
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    use_prefill_config: bool,
    num_requests: int,
    fp8: bool,
    tile_union: bool,
) -> None:
    """QSA sparse paged attention matches the dense reference.

    fp8 only changes the K/V cache dtype (e4m3 with a per-tensor scale pair) and
    the scales; the reference dequantizes the same cache with those scales, so
    both paths compare the production kernel against the reference on identical
    inputs. fp8=True additionally covers the host-side scale folding.
    tile_union=True passes the request boundaries, so the SM90 tile-union
    kernel serves the call; the selection's adjacent rows overlap by six of
    eight blocks, as a prefill's do.
    """
    torch.manual_seed(2)
    # One QSA attention problem: bf16 Q and paged K/V, a packed selection with
    # the trailing count column, block table and row-to-request map.
    head_dim = 256
    num_selected_pages = 64
    # Keep the newest page outside the synthetic top-k as causal headroom.
    num_pages_per_request = num_selected_pages + 1
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    q = torch.randn(
        num_rows, num_query_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    block_table = (
        torch.randperm(num_cache_blocks, device="cuda")
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows_per_request = math.ceil(num_rows / num_requests)
    row_indices = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    token_to_req = row_indices // rows_per_request
    # Uniform row split; the last request takes the remainder (possibly 0).
    request_row_counts = torch.full(
        (num_requests,), rows_per_request, device="cuda", dtype=torch.int32
    )
    request_row_counts[-1] = num_rows - rows_per_request * (num_requests - 1)

    # Mix context lengths: every third request is short-context, attending
    # to only its first few pages; the rest fill their cache.
    context_lengths = torch.full(
        (num_requests,),
        num_pages_per_request * page_size - 1,
        device="cuda",
        dtype=torch.int32,
    )
    short_requests = torch.arange(num_requests, device="cuda") % 3 == 1
    context_lengths[short_requests] = request_row_counts[short_requests] + 8
    block_topk = indexer_budget // indexer_compress_ratio
    compressed_blocks_per_page = page_size // indexer_compress_ratio
    selection = torch.arange(block_topk, device="cuda")
    selected_pages = selection % num_selected_pages
    selected_offsets = selection // num_selected_pages
    row_shifts = 2 * row_indices.unsqueeze(1)
    # Eight blocks per page; adjacent rows overlap by six of those eight.
    selected_offsets = (selected_offsets + row_shifts) % compressed_blocks_per_page
    block_indices = (selected_pages * compressed_blocks_per_page + selected_offsets).to(
        torch.int32
    )
    # Ascending, like the indexer's output for a fresh prefill: the expand
    # kernel keeps the first `visible` blocks, which must then be the blocks
    # before the row (the tile-union kernel drops entries past the row).
    block_indices = block_indices.sort(dim=1).values
    rows_within_request = row_indices % rows_per_request
    query_positions = (
        context_lengths[token_to_req.long()]
        - request_row_counts[token_to_req.long()]
        + rows_within_request
    ).to(torch.int64)
    sequence_lengths = context_lengths
    visible_blocks = torch.minimum(
        (query_positions + 1) // indexer_compress_ratio,
        sequence_lengths.index_select(0, token_to_req.long()) // indexer_compress_ratio,
    ).to(torch.int32)
    # +1: the packed trailing column holds each row's valid-entry count
    # (never a token index); the reference reads only the selection region.
    logical_indices = torch.empty(
        (num_rows, selection_width + 1), device="cuda", dtype=torch.int32
    )
    qsa_indexer_ops.expand_qsa_block_indices(
        block_indices,
        query_positions,
        visible_blocks,
        indexer_compress_ratio,
        indexer_budget,
        logical_indices,
    )

    scale = head_dim**-0.5
    tile_union_kwargs = {}
    if tile_union:
        max_seq_len = int(context_lengths.max())
        query_start_loc = torch.zeros(
            num_requests + 1, device="cuda", dtype=torch.int32
        )
        query_start_loc[1:] = torch.cumsum(request_row_counts, 0, dtype=torch.int32)
        qsa_tile_union.reserve_tile_union_scratch(
            q.device,
            max_tokens=num_rows,
            max_requests=num_requests,
            max_context_tokens=max_seq_len,
            selection_width=selection_width,
        )
        tile_union_kwargs = {
            "query_start_loc": query_start_loc,
            "seq_lens": context_lengths,
            "max_seq_len": max_seq_len,
        }

    if fp8:
        # A fixed non-unit pair (k != v) exercises the host-side scale folding
        # and catches a k/v swap; scales are host floats, as the layer exposes
        # them. Stored values are the scaled ones, as reshape_and_cache does.
        k_scale, v_scale = 0.5, 2.0
        k_cache = (k_cache / k_scale).to(torch.float8_e4m3fn)
        v_cache = (v_cache / v_scale).to(torch.float8_e4m3fn)
    else:
        k_scale, v_scale = 1.0, 1.0

    actual = torch.full_like(q, torch.nan)
    # Poisoned out buffer: the assert below fails if any actual row is left
    # unwritten, which is what lets the caller skip zero-filling it.
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=use_prefill_config,
        out=actual,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
        **tile_union_kwargs,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices[:, :selection_width],
        block_table,
        token_to_req,
        scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    expected = expected * torch.sigmoid(output_gate)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    if tile_union:
        # The compaction re-zeroes every bitmap word the scatter set, so a
        # second call sees no key of the first.
        again = torch.full_like(q, torch.nan)
        qsa_ops.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config=use_prefill_config,
            out=again,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
            **tile_union_kwargs,
        )
        torch.testing.assert_close(again, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.usefixtures("tile_union_serves_small_calls")
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="the tile-union prefill runs on sm_90",
)
@pytest.mark.parametrize("num_requests", [75, 256])
def test_qsa_tile_union_per_row_call_matches_reference(num_requests: int) -> None:
    """Independent selections make the call per-row; both engines write every row.

    Each request extends 8 rows over an 8192-token prefix and its rows select
    blocks disjoint from their neighbours', so the wide-tile share sends the
    call to the gated split-K kernel (4 splits below 2048 rows, 1 above). Two
    tiny requests (2 and 3 tokens) and one with a 7-token prefix cover the
    causal tail and the last block's window shift.
    """
    torch.manual_seed(11)
    device = torch.device("cuda")
    head_dim = 256
    page_size = 784
    rows_per_request = 8
    prefix = 8192
    block_topk = 512
    selection_width = block_topk * 4 + 3
    row_counts = torch.full((num_requests,), rows_per_request, dtype=torch.int64)
    row_counts[:3] = torch.tensor([5, 2, 3])
    context_lengths = torch.full((num_requests,), prefix + rows_per_request)
    context_lengths[:3] = torch.tensor([12, 2, 3])
    num_rows = int(row_counts.sum())
    query_start_loc = torch.zeros(num_requests + 1, dtype=torch.int32, device=device)
    query_start_loc[1:] = torch.cumsum(row_counts, 0).to(torch.int32)
    seq_lens = context_lengths.to(torch.int32).to(device)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, device=device, dtype=torch.int32),
        row_counts.to(device).to(torch.int32),
    )
    pages_per_request = prefix // page_size + 1
    num_cache_blocks = num_requests * pages_per_request
    block_table = (
        torch.randperm(num_cache_blocks, device=device)
        .reshape(num_requests, pages_per_request)
        .to(torch.int32)
    )
    q = torch.randn(num_rows, 6, head_dim, device=device, dtype=torch.bfloat16)
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        num_cache_blocks, page_size, 1, 2 * head_dim, device=device
    ).to(torch.bfloat16)
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)

    # Row j selects blocks 0-2 (the only complete blocks a short prefix makes
    # visible) and a 509-block window that moves 512 blocks per row.
    request_of_row = token_to_req.long()
    rows_within_request = (
        torch.arange(num_rows, device=device) - query_start_loc[request_of_row].long()
    )
    window_start = (rows_within_request * 512) % 1536
    blocks = (
        torch.cat(
            [
                torch.zeros(num_rows, 3, device=device, dtype=torch.int64),
                window_start[:, None] + torch.arange(509, device=device)[None, :],
            ],
            dim=1,
        )
        .sort(dim=1)
        .values
    )
    query_positions = (
        seq_lens[request_of_row].long()
        - (
            query_start_loc[request_of_row + 1].long()
            - query_start_loc[request_of_row].long()
        )
        + rows_within_request
    )
    visible_blocks = torch.minimum(
        (query_positions + 1) // 4, seq_lens[request_of_row].long() // 4
    ).to(torch.int32)
    logical_indices = torch.empty(
        (num_rows, selection_width + 1), device=device, dtype=torch.int32
    )
    qsa_indexer_ops.expand_qsa_block_indices(
        blocks.to(torch.int32),
        query_positions,
        visible_blocks,
        4,
        block_topk * 4,
        logical_indices,
    )
    max_seq_len = int(context_lengths.max())
    qsa_tile_union.reserve_tile_union_scratch(
        device,
        max_tokens=num_rows,
        max_requests=num_requests,
        max_context_tokens=max_seq_len,
        selection_width=selection_width,
    )
    actual = torch.full_like(q, torch.nan)
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=True,
        out=actual,
        output_gate=output_gate,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
    )
    scratch = _tile_union_scratch(device)
    torch.accelerator.synchronize()
    # The call took the per-row engine: at least half its tiles are wide.
    assert int(scratch.counter[0]) * 2 >= int(scratch.counter[1])
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices[:, :selection_width],
        block_table,
        token_to_req,
        head_dim**-0.5,
    ) * torch.sigmoid(output_gate)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _tile_union_scratch(device: torch.device):
    """The scratch entry `reserve_tile_union_scratch` files for this device."""
    index = device.index
    if index is None:
        index = torch.accelerator.current_device_index()
    return qsa_tile_union._SCRATCH[index]


def _short_union_call(
    cache_dtype: torch.dtype,
    k_scale: float,
    null_block_nan: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """One union-served call and its dense reference.

    520 rows of one request extend a 1024-token prefix. Row j selects blocks
    0..j % 3 plus the open group's tail, so every tile's union is 16 or 20
    tokens and ends with padding entries. Physical block 0 is outside the
    request's table, as the engine's null block is. `k_scale` and a V scale of
    2.0 dequant an fp8 cache; a bf16 cache keeps unit scales, as in the engine.
    Returns the output, the gated reference, the wide-tile count and the tile
    count.
    """
    device = torch.device("cuda")
    torch.manual_seed(5)
    head_dim, page_size, prefix, num_rows = 256, 64, 1024, 520
    block_topk = 512
    selection_width = block_topk * 4 + 3
    pages = prefix // page_size + 1
    q = torch.randn(num_rows, 6, head_dim, device=device, dtype=torch.bfloat16)
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(pages + 1, page_size, 1, 2 * head_dim, device=device)
    if null_block_nan:
        kv_cache[0] = float("nan")
    kv_cache = kv_cache.to(cache_dtype)
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    block_table = torch.arange(1, pages + 1, device=device, dtype=torch.int32)[None]
    token_to_req = torch.zeros(num_rows, device=device, dtype=torch.int32)
    query_start_loc = torch.tensor([0, num_rows], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([prefix], device=device, dtype=torch.int32)
    rows = torch.arange(num_rows, device=device)
    columns = torch.arange(block_topk, device=device)
    blocks = torch.minimum(columns[None], (rows % 3)[:, None])
    query_positions = prefix - num_rows + rows
    visible_blocks = (rows % 3 + 1).to(torch.int32)
    logical_indices = torch.empty(
        (num_rows, selection_width + 1), device=device, dtype=torch.int32
    )
    qsa_indexer_ops.expand_qsa_block_indices(
        blocks.to(torch.int32),
        query_positions,
        visible_blocks,
        4,
        block_topk * 4,
        logical_indices,
    )
    v_scale = 1.0 if cache_dtype == torch.bfloat16 else 2.0
    if cache_dtype == torch.bfloat16:
        k_scale = 1.0
    qsa_tile_union.reserve_tile_union_scratch(
        device,
        max_tokens=num_rows,
        max_requests=1,
        max_context_tokens=prefix,
        selection_width=selection_width,
    )
    actual = torch.full_like(q, torch.nan)
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=True,
        out=actual,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        max_seq_len=prefix,
    )
    counter = _tile_union_scratch(device).counter
    torch.accelerator.synchronize()
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices[:, :selection_width],
        block_table,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    ) * torch.sigmoid(output_gate)
    return actual, expected, int(counter[0]), int(counter[1])


@requires_qsa_kernels
@pytest.mark.usefixtures("tile_union_serves_small_calls")
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="the tile-union prefill runs on sm_90",
)
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_tile_union_padding_entries_do_not_read_the_null_block(
    cache_dtype: torch.dtype,
) -> None:
    """A NaN null block stays out of the output when a tile has padding entries.

    Padding entries have no member, but their values enter the V dot product as
    `0 * value`, which is NaN for a NaN value. They must read a block of the
    request, not physical block 0.
    """
    actual, expected, wide, tiles = _short_union_call(
        cache_dtype, k_scale=0.5, null_block_nan=True
    )
    assert wide * 2 < tiles  # the union kernel wrote every row
    assert torch.isfinite(actual.float()).all()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.usefixtures("tile_union_serves_small_calls")
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="the tile-union prefill runs on sm_90",
)
@pytest.mark.parametrize("k_scale", [-0.5, 0.0], ids=["negative", "zero"])
def test_qsa_tile_union_matches_reference_for_non_positive_k_scale(
    k_scale: float,
) -> None:
    """The folded K scale may be zero or negative; masked logits stay masked.

    The K scale multiplies the softmax scale. Scaling after the mask turns
    `-inf` into `+inf` or NaN for a non-positive scale.
    """
    actual, expected, wide, tiles = _short_union_call(
        torch.float8_e4m3fn, k_scale=k_scale, null_block_nan=False
    )
    assert wide * 2 < tiles
    assert torch.isfinite(actual.float()).all()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _check_tile_union_warmup_covers_every_call() -> None:
    from vllm.triton_utils import triton

    torch.manual_seed(5)
    device = torch.device("cuda")
    head_dim = 256
    page_size = 784
    selection_width = 2051
    block_topk = 512
    num_requests = 40
    rows_per_request = 64
    num_rows = num_requests * rows_per_request
    pages_per_request = 12
    num_cache_blocks = num_requests * pages_per_request
    context = pages_per_request * page_size - 1
    kv_cache = torch.randn(
        num_cache_blocks, page_size, 1, 2 * head_dim, device=device
    ).to(torch.bfloat16)
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    block_table = (
        torch.randperm(num_cache_blocks, device=device)
        .reshape(num_requests, pages_per_request)
        .to(torch.int32)
    )
    q = torch.randn(num_rows, 6, head_dim, device=device, dtype=torch.bfloat16)
    output_gate = torch.randn_like(q)
    query_start_loc = torch.arange(
        0, num_rows + 1, rows_per_request, device=device, dtype=torch.int32
    )
    seq_lens = torch.full((num_requests,), context, device=device, dtype=torch.int32)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, device=device, dtype=torch.int32), rows_per_request
    )
    rows_within_request = torch.arange(num_rows, device=device) % rows_per_request
    query_positions = context - rows_per_request + rows_within_request
    visible_blocks = torch.minimum(
        (query_positions + 1) // 4, torch.full_like(query_positions, context) // 4
    ).to(torch.int32)
    logical_indices = torch.empty(
        (num_rows, selection_width + 1), device=device, dtype=torch.int32
    )

    def selection(disjoint: bool) -> torch.Tensor:
        # Overlapping rows select blocks j .. j + 511 (a union call); disjoint
        # rows take one of four 512-block windows by their row (a per-row call).
        offsets = torch.arange(block_topk, device=device)[None, :]
        if disjoint:
            blocks = (rows_within_request % 4)[:, None] * block_topk + offsets
        else:
            blocks = (rows_within_request[:, None] + offsets) % (context // 4)
        qsa_indexer_ops.expand_qsa_block_indices(
            blocks.sort(dim=1).values.to(torch.int32),
            query_positions,
            visible_blocks,
            4,
            block_topk * 4,
            logical_indices,
        )
        return logical_indices

    qsa_tile_union.reserve_tile_union_scratch(
        device,
        max_tokens=num_rows,
        max_requests=num_requests,
        max_context_tokens=context,
        selection_width=selection_width,
    )
    qsa_ops.warmup_qsa_sparse_paged_attention(
        kv_cache.transpose(1, 2),
        block_table,
        num_query_heads=6,
        selection_width=selection_width,
        union_row_mode=True,
    )
    qsa_tile_union.warmup_qsa_tile_union(
        kv_cache.transpose(1, 2),
        block_table,
        num_query_heads=6,
        selection_width=selection_width,
    )

    def fail_compile(**kwargs):
        pytest.fail(f"QSA compiled after warmup: {kwargs.get('fn')}")

    scratch = _tile_union_scratch(device)
    # (rows, disjoint): union calls with few tiles, with many tiles below the
    # side-stream row count and above it, then per-row calls at 4 splits and
    # at 1 split.
    cases = [
        (576, False),
        (1024, False),
        (num_rows, False),
        (1024, True),
        (num_rows, True),
    ]
    # The selections are built before the hook: the indexer's expansion
    # kernel is not under test and may still compile.
    selections = [selection(disjoint).clone() for _, disjoint in cases]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(triton.knobs.runtime, "jit_post_compile_hook", fail_compile)
        for (rows, disjoint), indices in zip(cases, selections, strict=True):
            requests = rows // rows_per_request
            actual = qsa_ops.qsa_sparse_paged_attention(
                q[:rows],
                k_cache,
                v_cache,
                indices[:rows],
                block_table,
                token_to_req[:rows],
                use_prefill_config=True,
                output_gate=output_gate[:rows],
                query_start_loc=query_start_loc[: requests + 1],
                seq_lens=seq_lens[:requests],
                max_seq_len=context,
            )
            torch.accelerator.synchronize()
            # The gate ran on every tile of the call; a counter left at zero
            # would otherwise read as "wide".
            tiles = int(scratch.counter[1])
            assert tiles == rows // 8, (rows, disjoint, tiles)
            wide = int(scratch.counter[0]) * 2 >= tiles
            assert wide == disjoint, (rows, disjoint, wide)
            expected = _qsa_sparse_paged_attention_reference(
                q[:rows],
                k_cache,
                v_cache,
                indices[:rows, :selection_width],
                block_table,
                token_to_req[:rows],
                head_dim**-0.5,
            ) * torch.sigmoid(output_gate[:rows])
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@create_new_process_for_each_test("spawn")
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="the tile-union prefill runs on sm_90",
)
def test_qsa_tile_union_warmup_covers_every_call() -> None:
    """Union calls of both launch shapes and per-row calls compile nothing."""
    # The spawned process does not run the fixture, and these calls are
    # smaller than the production row gate.
    with pytest.MonkeyPatch.context() as patch:
        _serve_small_calls(patch)
        _check_tile_union_warmup_covers_every_call()


@requires_qsa_kernels
@pytest.mark.usefixtures("tile_union_serves_small_calls")
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="the tile-union prefill runs on sm_90",
)
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("lead_rows", [512, 2048], ids=["inline", "side_stream"])
def test_qsa_tile_union_falls_back_per_tile(
    cache_dtype: torch.dtype, lead_rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiles over the union limit take the per-row kernel; the rest the union.

    The first `lead_rows` rows of one request select the same 512 blocks. The
    next eight shift 16 blocks per row (a union of 624, the limit) and the
    last sixteen 32 blocks per row (a union of 736). Neighbours share at least
    15/16 of their blocks, so no tile is wide and the call is not a per-row
    one: both engines write the output, also with the per-row kernel on the
    side stream.
    """
    torch.manual_seed(23)
    device = torch.device("cuda")
    # The expansion appends the tokens of each row's open group (the causal
    # tail), and the positions of eight consecutive rows span two groups.
    open_groups = 2
    limit = 624 + open_groups
    monkeypatch.setattr(
        qsa_tile_union,
        "MAX_UNION_BLOCKS",
        {torch.bfloat16: limit, torch.float8_e4m3fn: limit},
    )
    head_dim, page_size = 256, 784
    block_topk = 512
    selection_width = block_topk * 4 + 3
    shifts = torch.cat(
        [torch.zeros(lead_rows), 16 * torch.arange(8), 32 * torch.arange(16)]
    )
    num_rows = shifts.numel()
    served_rows = lead_rows + 8
    context = 6144
    pages = context // page_size + 1
    q = torch.randn(num_rows, 6, head_dim, device=device, dtype=torch.bfloat16)
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        pages + 1, page_size, 1, 2 * head_dim, device=device, dtype=torch.bfloat16
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    if cache_dtype == torch.float8_e4m3fn:
        k_scale, v_scale = 0.5, 2.0
        k_cache = (k_cache / k_scale).to(cache_dtype)
        v_cache = (v_cache / v_scale).to(cache_dtype)
    else:
        k_scale = v_scale = 1.0
    block_table = torch.arange(1, pages + 1, device=device, dtype=torch.int32)[None]
    token_to_req = torch.zeros(num_rows, device=device, dtype=torch.int32)
    query_start_loc = torch.tensor([0, num_rows], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([context], device=device, dtype=torch.int32)
    rows = torch.arange(num_rows, device=device)
    blocks = shifts.to(device)[:, None] + torch.arange(block_topk, device=device)[None]
    query_positions = context - num_rows + rows
    visible_blocks = torch.minimum(
        (query_positions + 1) // 4, torch.full_like(query_positions, context) // 4
    ).to(torch.int32)
    logical_indices = torch.empty(
        (num_rows, selection_width + 1), device=device, dtype=torch.int32
    )
    qsa_indexer_ops.expand_qsa_block_indices(
        blocks.to(torch.int32),
        query_positions,
        visible_blocks,
        4,
        block_topk * 4,
        logical_indices,
    )
    qsa_tile_union.reserve_tile_union_scratch(
        device,
        max_tokens=num_rows,
        max_requests=1,
        max_context_tokens=context,
        selection_width=selection_width,
    )
    actual = torch.full_like(q, torch.nan)
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=True,
        out=actual,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        max_seq_len=context,
    )
    scratch = _tile_union_scratch(device)
    torch.accelerator.synchronize()
    tiles = num_rows // 8
    assert int(scratch.counter[0]) == 0  # no wide tile: not a per-row call
    assert int(scratch.counter[1]) == tiles
    assert scratch.row_mode[:served_rows].eq(1).all()
    assert scratch.row_mode[served_rows:num_rows].eq(0).all()
    unions = scratch.ucnt[:tiles]
    assert unions[: lead_rows // 8].eq(512 + open_groups).all()
    assert int(unions[lead_rows // 8]) == limit
    assert (unions[lead_rows // 8 + 1 :] > qsa_tile_union.WIDE_BLOCKS).all()
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices[:, :selection_width],
        block_table,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    ) * torch.sigmoid(output_gate)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="the tile-union prefill runs on sm_90",
)
@pytest.mark.parametrize(
    ("num_rows", "max_seq_len", "cache_dtype", "num_query_heads", "expected"),
    [
        pytest.param(6143, 8192, torch.float8_e4m3fn, 6, False, id="fp8_below_rows"),
        pytest.param(6144, 8192, torch.float8_e4m3fn, 6, True, id="fp8_at_rows"),
        pytest.param(5119, 8192, torch.bfloat16, 6, False, id="bf16_below_rows"),
        pytest.param(5120, 8192, torch.bfloat16, 6, True, id="bf16_at_rows"),
        pytest.param(8192, 16384, torch.float8_e4m3fn, 6, True, id="long_context"),
        pytest.param(8192, 8192, torch.float8_e4m3fn, 12, False, id="heads_12"),
        pytest.param(8192, 8192, torch.float8_e4m3fn, 8, True, id="heads_8"),
    ],
)
def test_qsa_tile_union_eligible(
    num_rows: int,
    max_seq_len: int,
    cache_dtype: torch.dtype,
    num_query_heads: int,
    expected: bool,
) -> None:
    """The dispatch reads the row count per cache dtype and the head split.

    A long context alone keeps a call on the union engine: its tiles over the
    union limit fall back one by one.
    """
    device = torch.device("cuda")
    qsa_tile_union.reserve_tile_union_scratch(
        device,
        max_tokens=8192,
        max_requests=1,
        max_context_tokens=16384,
        selection_width=2051,
    )
    q = torch.empty(num_rows, num_query_heads, 256, device=device)
    k_cache = torch.empty(1, 784, 1, 256, device=device, dtype=cache_dtype)
    indices = torch.zeros(num_rows, 2052, device=device, dtype=torch.int32)
    query_start_loc = torch.tensor([0, num_rows], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([max_seq_len], device=device, dtype=torch.int32)
    eligible = qsa_tile_union.tile_union_eligible(
        q,
        k_cache,
        indices,
        use_prefill_config=True,
        valid_counts=None,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
    )
    assert eligible is expected


@requires_qsa_kernels
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the fp8 kernel runs on sm_100/sm_103",
)
# Per-rank heads at TP1/2/4/8.
@pytest.mark.parametrize(
    "num_query_heads,num_kv_heads", [(24, 2), (12, 1), (6, 1), (3, 1)]
)
@pytest.mark.parametrize("num_requests", [20, 100])
def test_qsa_fp8_kernel_correctness(
    num_query_heads: int, num_kv_heads: int, num_requests: int
) -> None:
    """The Blackwell fp8 kernel matches the dense reference.

    An MTP-verify-shaped batch (num_requests x 4 rows) over the engine's fp8
    cache layout (each token's per-head K|V side by side, page 1920). Covers
    short contexts (masked tails) and a CUDA-graph padding row, which must
    stay zero.
    """
    cpu_generator = torch.Generator().manual_seed(0)
    generator = torch.Generator(device="cuda").manual_seed(0)
    head_dim, page_size = 256, 1920
    rows_per_request, selection_width = 4, 2051
    num_rows = num_requests * rows_per_request
    context_lengths = torch.randint(
        600, 3 * page_size, (num_requests,), generator=cpu_generator
    ).tolist()
    pages = [math.ceil(length / page_size) for length in context_lengths]
    block_table = torch.full(
        (num_requests, max(pages)), -1, device="cuda", dtype=torch.int32
    )
    physical_pages = torch.randperm(
        sum(pages), device="cuda", dtype=torch.int32, generator=generator
    )
    for request, (first, count) in enumerate(
        zip(itertools.accumulate([0] + pages[:-1]), pages)
    ):
        block_table[request, :count] = physical_pages[first : first + count]
    token_to_req = torch.arange(
        num_requests, device="cuda", dtype=torch.int32
    ).repeat_interleave(rows_per_request)
    token_to_req[-1] = -1  # CUDA-graph padding
    logical_indices = torch.full(
        (num_rows, selection_width + 1), -1, device="cuda", dtype=torch.int32
    )
    for row in range(num_rows):
        length = context_lengths[row // rows_per_request]
        count = min(length, selection_width)
        logical_indices[row, :count] = torch.randperm(
            length, device="cuda", generator=generator
        )[:count]
        logical_indices[row, selection_width] = count
    kv_cache = (
        torch.randn(
            sum(pages),
            page_size,
            num_kv_heads,
            2 * head_dim,
            device="cuda",
            generator=generator,
        )
        .to(torch.bfloat16)
        .to(torch.float8_e4m3fn)
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    q = torch.randn(
        num_rows, num_query_heads, head_dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    output_gate = torch.randn(
        num_rows, num_query_heads, head_dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    k_scale, v_scale = 0.5, 2.0
    # The comparison is vacuous if the public entry does not dispatch to the
    # fp8 kernel at this shape.
    assert qsa_fp8_ops.use_fp8_decode_kernel(num_rows * num_kv_heads, k_cache.dtype)

    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=False,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices[:, :selection_width],
        block_table,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    expected = expected * torch.sigmoid(output_gate)

    # The reference computes garbage for the padding row (request -1); the
    # kernel must leave it zero.
    torch.testing.assert_close(actual[:-1], expected[:-1], rtol=2e-2, atol=2e-2)
    assert not actual[-1].any()


@requires_qsa_kernels
# 33 FP8 rows x 2 KV heads cross the Blackwell FP8 decode-kernel threshold.
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "large-fp8"])
def test_qsa_attention_consumes_hisparse_physical_indices(fp8: bool) -> None:
    """Resolved HiSparse rows bypass the logical block table on padded pages."""
    from vllm.v1.hisparse.runtime import PagedCacheView

    if fp8 and not current_platform.has_device_capability(89):
        pytest.skip("Native FP8 pointers require sm_89 or newer")

    torch.manual_seed(7)
    num_blocks, block_size, num_kv_heads, head_dim = 4, 16, 2, 64
    row_width = num_kv_heads * 2 * head_dim
    block_stride = (2 * block_size + 1) * row_width
    storage_dtype = torch.uint8 if fp8 else torch.bfloat16
    k_scale, v_scale = (0.5, 2.0) if fp8 else (1.0, 1.0)
    backing = torch.full(
        (num_blocks * block_stride,), 7, device="cuda", dtype=storage_dtype
    )
    view = PagedCacheView.bind(
        backing.view(torch.uint8),
        dtype=backing.dtype,
        row_width=row_width,
        byte_offset=block_size * row_width * backing.element_size(),
        block_stride=block_stride * backing.element_size(),
        num_blocks=num_blocks,
        block_size=block_size,
    )
    original = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    original_key, original_value = original.split(head_dim, dim=-1)
    if fp8:
        original_key = (original_key.float() / k_scale).to(torch.float8_e4m3fn)
        original_value = (original_value.float() / v_scale).to(torch.float8_e4m3fn)
    stored = torch.cat(
        (original_key.view(storage_dtype), original_value.view(storage_dtype)), dim=-1
    )
    view.cache.copy_(stored.flatten(2))
    attention_cache = view.attention_cache.unflatten(-1, (num_kv_heads, 2 * head_dim))
    key_cache, value_cache = attention_cache.split(head_dim, dim=-1)
    if fp8:
        key_cache = key_cache.view(torch.float8_e4m3fn)
        value_cache = value_cache.view(torch.float8_e4m3fn)
    selected = torch.tensor(
        [[55, 2, 43, -1, -1], [16, 63, 33, 6, 30], [-1, -1, -1, -1, -1]],
        device="cuda",
        dtype=torch.int32,
    ).repeat(11 if fp8 else 1, 1)
    counts = (selected >= 0).sum(dim=1, keepdim=True, dtype=torch.int32)
    physical_rows = torch.where(
        selected >= 0,
        selected // block_size * view.attention_block_stride + selected % block_size,
        -1,
    )
    # Counts stay in the logical packed buffer; resolved rows have no count.
    logical_packed = torch.cat((selected, counts), dim=1)
    num_rows = selected.shape[0]
    q = torch.randn(num_rows, 24, head_dim, device="cuda", dtype=torch.bfloat16)
    output_gate = torch.randn_like(q)
    token_to_req = torch.zeros(num_rows, device="cuda", dtype=torch.int32)
    identity = torch.arange(num_blocks, device="cuda", dtype=torch.int32)[None]
    expected = _qsa_sparse_paged_attention_reference(
        q,
        original_key,
        original_value,
        selected,
        identity,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    ) * torch.sigmoid(output_gate)

    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        key_cache,
        value_cache,
        physical_rows,
        identity.roll(1, dims=1),
        token_to_req,
        use_prefill_config=False,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
        valid_counts=logical_packed[:, -1],
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.parametrize("fp8", [False, True])
def test_qsa_short_query_graph_ignores_stale_selection_tail(fp8: bool) -> None:
    """Graph replay with a smaller live count skips stale physical rows."""
    from vllm.triton_utils import triton

    if fp8 and not current_platform.has_device_capability(89):
        pytest.skip("Native FP8 pointers require sm_89 or newer")

    torch.manual_seed(617)
    q = torch.randn(3, 6, 256, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    cache = torch.randn(2, 1600, 1, 512, device="cuda", dtype=torch.bfloat16)
    if fp8:
        cache = cache.to(torch.float8_e4m3fn)
    keys, values = cache.split(256, dim=-1)
    block_table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    requests = torch.zeros(3, device="cuda", dtype=torch.int32)
    selection_width = 65
    # Rows past the live count keep the entries of an earlier, longer selection.
    physical_rows = torch.arange(
        selection_width, device="cuda", dtype=torch.int32
    ).repeat(3, 1)
    # The runtime passes the packed selection buffer's trailing count column.
    packed = torch.zeros((3, selection_width + 1), device="cuda", dtype=torch.int32)
    counts = packed[:, -1]
    counts.fill_(selection_width)
    out = torch.empty(3, 6, 256, device="cuda", dtype=torch.bfloat16)
    k_scale, v_scale = (0.5, 2.0) if fp8 else (1.0, 1.0)
    warm_cache = cache.view(torch.uint8) if fp8 else cache
    qsa_ops.warmup_qsa_sparse_paged_attention(
        warm_cache.transpose(1, 2),
        block_table,
        num_query_heads=6,
        selection_width=selection_width,
        physical_indices=True,
    )

    def invoke():
        return qsa_ops.qsa_sparse_paged_attention(
            q,
            keys,
            values,
            physical_rows,
            block_table,
            requests,
            use_prefill_config=False,
            out=out,
            k_scale=k_scale if fp8 else None,
            v_scale=v_scale if fp8 else None,
            output_gate=gate,
            valid_counts=counts,
        )

    def fail_compile(**kwargs):
        pytest.fail(f"QSA compiled after warmup: {kwargs.get('fn')}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(triton.knobs.runtime, "jit_post_compile_hook", fail_compile)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            invoke()
        for count in (65, 17, 0, 65):
            counts.fill_(count)
            wanted_rows = physical_rows.clone()
            wanted_rows[:, count:] = -1
            expected = _qsa_sparse_paged_attention_reference(
                q,
                keys,
                values,
                wanted_rows,
                block_table,
                requests,
                256**-0.5,
                k_scale=k_scale,
                v_scale=v_scale,
            ) * torch.sigmoid(gate.float())
            graph.replay()
            torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


@requires_qsa_kernels
@pytest.mark.parametrize("all_context_pages_resident", [False, True])
def test_qsa_hisparse_prefill_ignores_unused_request_table_rows(
    tmp_path, dist_init, workspace_init, all_context_pages_resident: bool
) -> None:
    """Unequal active lengths and reordered state slots keep the right KV rows."""
    from dataclasses import replace

    from transformers import Qwen4ExpTextConfig

    from vllm.config import AttentionConfig, HiSparseConfig, set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.hisparse.runtime import (
        allocate_pinned_host_pool,
        release_pinned_state,
    )

    torch.manual_seed(7)
    num_blocks, block_size, heads, dim = 8, 16, 2, 64
    config = Qwen4ExpTextConfig(
        **_TINY_QSA_TEXT_CONFIG,
        architectures=["Qwen4ExpForCausalLM"],
        num_hidden_layers=1,
        layer_types=["full_attention"],
        intermediate_size=512,
        partial_rotary_factor=1.0,
        ple_layer_ids=[],
    )
    config.save_pretrained(tmp_path)
    vllm_config = EngineArgs(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        block_size=block_size,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(),
            indexer_kv_dtype="bf16",
        ),
        kv_transfer_config=_HISPARSE_KV_TRANSFER_CONFIG,
    ).create_engine_config()
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        owner = Qwen4ExpQSAAttention(
            vllm_config=vllm_config,
            config=config,
            layer_id=0,
            topk_indices_buffer=torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                _qwen4_exp_model.get_qsa_topk_buffer_width(config),
                dtype=torch.int32,
            ),
            prefix="model.layers.0.self_attn",
        )
        owner.process_weights_after_loading()
    row_width = heads * 2 * dim
    original = torch.randn(
        num_blocks, block_size, heads, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    original[6].fill_(17)
    original[7].fill_(-19)
    backing = original.flatten().clone()
    source_table = torch.tensor(
        [[1, 2, 0], [3, 4, 5], [6, 6, 6], [7, 7, 7]],
        device="cuda",
        dtype=torch.int32,
    )
    resident_table = source_table.clone()
    if not all_context_pages_resident:
        resident_table[1, 0] = 0
    # Residency uses persistent state rows, independent of this batch's order.
    state_indices = torch.tensor([1, 0, 2, 3], device="cuda", dtype=torch.int32)
    resident_table = resident_table.index_select(0, state_indices)
    slots = torch.tensor([31, 32, 79, 80], device="cuda", dtype=torch.int64)
    requests = torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.int32)
    positions = torch.tensor([15, 16, 31, 32], device="cuda", dtype=torch.int64)
    selection = torch.arange(33, device="cuda", dtype=torch.int32).expand(4, -1)
    selection = selection.masked_fill(selection > positions[:, None], -1)
    q = torch.zeros(4, 24, dim, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros(4, heads, dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    hidden = torch.eye(4, 256, device="cuda", dtype=torch.bfloat16)
    # Real projections produce Q=K=gate=0 and the specified V rows. Output
    # projection selects two Q heads from each KV head, exercising both shards.
    output_columns = torch.cat((torch.arange(128), torch.arange(768, 896))).cuda()
    with torch.no_grad():
        for parameter in owner.parameters():
            parameter.zero_()
        owner.qkv_proj.weight[
            2 * owner.q_size + owner.kv_size : 2 * owner.q_size + 2 * owner.kv_size,
            :4,
        ].copy_(value.flatten(1).transpose(0, 1))
        owner.o_proj.weight[torch.arange(256, device="cuda"), output_columns] = 1
    common = CommonAttentionMetadata(
        num_actual_tokens=4,
        num_reqs=2,
        max_query_len=2,
        query_start_loc=torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 4], dtype=torch.int32),
        max_seq_len=33,
        seq_lens=torch.tensor([17, 33], device="cuda", dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([17, 33], dtype=torch.int32),
        block_table_tensor=source_table[:2],
        slot_mapping=slots,
    )
    builder = owner.get_attn_backend().get_builder_cls()(
        owner.get_kv_cache_config(vllm_config).spec,
        [owner.layer_name],
        vllm_config,
        torch.device("cuda"),
    )
    all_metadata = {owner.layer_name: builder.build(0, common)}
    for side_cache, table in (
        (owner.indexer.raw_key_cache, torch.tensor([[1], [2]], dtype=torch.int32)),
        (owner.indexer.compressed_key_cache, source_table[:2]),
    ):
        spec = side_cache.get_kv_cache_config(vllm_config).spec
        assert isinstance(spec, AttentionSpec)
        side_cache.bind_kv_cache(
            torch.zeros(
                num_blocks, 1, spec.num_states, 128, device="cuda", dtype=spec.dtype
            )
        )
        all_metadata[side_cache.prefix] = QSAIndexerMetadataBuilder(
            spec, [side_cache.prefix], vllm_config, torch.device("cuda")
        ).build(0, replace(common, block_table_tensor=table.cuda()))
    cache = owner.hisparse_cache
    assert cache is not None
    runtime = cache.runtime
    cache.bind_cache(
        backing.view(torch.uint8),
        byte_offset=0,
        block_stride=block_size * row_width * backing.element_size(),
        num_blocks=num_blocks,
        block_size=block_size,
        block_table=resident_table,
        slot_mapping=slots,
    )
    assert cache.view is not None
    cache.source_block_table = source_table
    runtime.request_state_indices = state_indices
    cache.all_context_pages_resident = all_context_pages_resident
    owner.bind_kv_cache(original.transpose(1, 2))
    host, registered = allocate_pinned_host_pool(original.nbytes)
    try:
        host_rows = host.view(original.dtype).view(-1, row_width)
        host_rows.copy_(original.flatten(2).reshape(-1, row_width).cpu())
        runtime.bind_source_cache(host_rows, registered_host_pool=registered)
        if not all_context_pages_resident:
            # Only host retains this selected history page.
            cache.view.cache[3].fill_(29)
        new_rows = torch.cat((key, value), dim=-1)
        reference = original.clone()
        reference[slots // block_size, slots % block_size] = new_rows
        reference_k, reference_v = reference.split(dim, dim=-1)
        expected = (
            _qsa_sparse_paged_attention_reference(
                q,
                reference_k,
                reference_v,
                selection,
                source_table[:2],
                requests,
                dim**-0.5,
            )
            * 0.5
        )
        expected = expected.flatten(1)[:, output_columns]
        # Two active requests need five pages; max-length staging reserves six.
        # The unused capacity must not index row 2 of the two-row seq_lens.
        with (
            torch.inference_mode(),
            set_current_vllm_config(vllm_config),
            set_forward_context(all_metadata, vllm_config, num_tokens=4),
        ):
            actual = owner(positions, hidden)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        stored_rows = cache.view.cache[slots // block_size, slots % block_size]
        torch.testing.assert_close(
            stored_rows.view(new_rows.dtype).reshape_as(new_rows),
            new_rows,
            rtol=0,
            atol=0,
        )
        if not all_context_pages_resident:
            assert torch.all(cache.view.cache[3] == 29)
    finally:
        release_pinned_state([registered])


@requires_qsa_kernels
@pytest.mark.parametrize("decode_query_len", [1, 2, 3, 4])
def test_qsa_split_selection_correctness(workspace_init, decode_query_len: int) -> None:
    query_lens = [decode_query_len, decode_query_len, 33]
    rows, heads, head_dim = sum(query_lens), 4, 128
    token_topk, compress_ratio = 2048, 4
    torch.manual_seed(13)
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(120, 16, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    page_table = torch.arange(120, device="cuda", dtype=torch.int32).view(3, 40)
    token_to_req = torch.repeat_interleave(
        torch.arange(3, device="cuda", dtype=torch.int32),
        torch.tensor(query_lens, device="cuda"),
    )
    query_start_loc = torch.tensor(
        [0, decode_query_len, 2 * decode_query_len, rows],
        device="cuda",
        dtype=torch.int32,
    )
    sequence_lengths = torch.full((3,), 2560, device="cuda", dtype=torch.int32)
    query_positions = torch.cat(
        [
            torch.arange(2560 - query_len, 2560, device="cuda")
            for query_len in query_lens
        ]
    )

    block_indices = torch.empty(
        rows,
        token_topk // compress_ratio,
        device="cuda",
        dtype=torch.int32,
    )
    visible_blocks = torch.minimum(
        (query_positions + 1) // compress_ratio,
        sequence_lengths.index_select(0, token_to_req.long()) // compress_ratio,
    ).to(torch.int32)
    num_decode_tokens = 2 * decode_query_len
    decode_slice = slice(0, num_decode_tokens)
    qsa_indexer_ops.qsa_select_paged_decode(
        q[decode_slice],
        cache,
        page_table[:2],
        visible_blocks[decode_slice],
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices[decode_slice],
    )
    prefill_slice = slice(num_decode_tokens, rows)
    qsa_indexer_ops.init_gvr2(rows)
    qsa_indexer_ops.qsa_select_paged_prefill(
        q[prefill_slice],
        cache,
        page_table[2:],
        query_start_loc[2:],
        visible_blocks[prefill_slice],
        token_topk,
        compress_ratio,
        query_lens[-1],
        block_indices[prefill_slice],
        max_seq_len=sequence_lengths.max().item(),
    )
    # +1: the packed trailing count column (never a token index; excluded
    # from the comparison).
    actual = torch.empty(
        (rows, token_topk + compress_ratio), device="cuda", dtype=torch.int32
    )
    qsa_indexer_ops.expand_qsa_block_indices(
        block_indices,
        query_positions,
        visible_blocks,
        compress_ratio,
        token_topk,
        actual,
    )
    expected_blocks = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )
    expected = _expand_qsa_indices_reference(
        expected_blocks,
        query_positions,
        sequence_lengths.index_select(0, token_to_req.long()),
        compress_ratio,
        token_topk,
    )

    torch.testing.assert_close(
        actual[:, : token_topk + compress_ratio - 1].sort().values,
        expected.sort().values,
    )


@requires_qsa_kernels
def test_qsa_selection_handles_no_complete_compressed_blocks(workspace_init) -> None:
    q = torch.zeros(2, 4, 8, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(1, 16, 1, 8, device="cuda", dtype=torch.bfloat16)
    page_table = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    query_positions = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    visible_blocks = torch.zeros(2, device="cuda", dtype=torch.int32)

    block_indices = torch.empty((2, 512), device="cuda", dtype=torch.int32)
    qsa_indexer_ops.init_gvr2(2)
    qsa_indexer_ops.qsa_select_paged_prefill(
        q,
        cache,
        page_table,
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        visible_blocks,
        token_topk=2048,
        compress_ratio=4,
        max_query_len=2,
        block_indices=block_indices,
        max_seq_len=64,  # clamps to the page-table capacity
    )
    selected = torch.empty((2, 2052), device="cuda", dtype=torch.int32)
    qsa_indexer_ops.expand_qsa_block_indices(
        block_indices,
        query_positions,
        visible_blocks,
        compress_ratio=4,
        token_topk=2048,
        out=selected,
    )

    assert selected[0, :2].tolist() == [0, 1]
    assert selected[1, :3].tolist() == [0, 1, 2]
    assert torch.all(selected[0, 2:2051] == -1)
    assert torch.all(selected[1, 3:2051] == -1)
    # The packed trailing column holds each row's valid-entry count.
    assert selected[:, 2051].tolist() == [2, 3]


@requires_qsa_kernels
def test_qsa_streaming_compression_and_compressor_state_store_match_reference() -> None:
    head_dim = 8
    current_pairs = [
        *((0, position) for position in range(2, 9)),
        *((1, position) for position in range(5, 11)),
    ]

    def key_row(request: int, position: int) -> torch.Tensor:
        return (
            torch.arange(head_dim, dtype=torch.float32) + request * 1000 + position * 10
        )

    def position_row(request: int, position: int) -> torch.Tensor:
        return torch.tensor(
            [
                request * 1000 + position,
                request * 1000 + position + 100,
                request * 1000 + position + 200,
            ],
            dtype=torch.int64,
        )

    raw_keys = (
        torch.stack([key_row(request, position) for request, position in current_pairs])
        .unsqueeze(1)
        .to(device="cuda", dtype=torch.bfloat16)
    )
    raw_positions = (
        torch.stack(
            [position_row(request, position) for request, position in current_pairs]
        )
        .unsqueeze(1)
        .to(device="cuda")
    )
    token_to_req = torch.tensor(
        [request for request, _ in current_pairs],
        dtype=torch.int32,
        device="cuda",
    )
    logical_positions = torch.tensor(
        [position for _, position in current_pairs],
        dtype=torch.int64,
        device="cuda",
    )
    query_start_loc = torch.tensor([0, 7, 13], dtype=torch.int32, device="cuda")
    compressor_state_block_table = torch.tensor(
        [[1], [2]], dtype=torch.int32, device="cuda"
    )
    compressor_state_cache = torch.zeros(
        3, 4, 1, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    rope_cache = torch.zeros(3, 4, 1, 3, dtype=torch.int64, device="cuda")
    for request, position, block in ((0, 0, 1), (0, 1, 1), (1, 4, 2)):
        compressor_state_cache[block, position % 4, 0] = key_row(request, position).to(
            device="cuda", dtype=torch.bfloat16
        )
        rope_cache[block, position % 4, 0] = position_row(request, position).to("cuda")

    compressed_slots = torch.full(
        (len(current_pairs),), -1, dtype=torch.int64, device="cuda"
    )
    valid_rows = torch.tensor([1, 5, 9], dtype=torch.int64, device="cuda")
    compressed_slots[valid_rows] = torch.arange(3, device="cuda")
    pooled, first_positions = qsa_ops.qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        compressor_state_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    pooled_without_rope, scalar_first_positions = (
        qsa_ops.qsa_compress_groups_with_ratio(
            raw_keys,
            raw_positions,
            compressor_state_cache,
            compressor_state_block_table,
            token_to_req,
            query_start_loc,
            logical_positions,
            compressed_slots,
            compress_ratio=4,
        )
    )

    groups = [
        [(0, position) for position in range(0, 4)],
        [(0, position) for position in range(4, 8)],
        [(1, position) for position in range(4, 8)],
    ]
    expected_pooled = (
        torch.stack(
            [
                torch.stack([key_row(*pair) for pair in group]).mean(dim=0)
                for group in groups
            ]
        )
        .unsqueeze(1)
        .to(device="cuda", dtype=torch.bfloat16)
    )
    expected_positions = torch.stack(
        [position_row(0, 0), position_row(0, 4), position_row(1, 4)]
    ).to("cuda")
    expected_scalar_positions = torch.tensor(
        [[0, 0, 0], [4, 4, 4], [4, 4, 4]],
        dtype=torch.int64,
        device="cuda",
    )

    torch.testing.assert_close(pooled[valid_rows], expected_pooled)
    torch.testing.assert_close(pooled_without_rope[valid_rows], expected_pooled)
    torch.testing.assert_close(first_positions[valid_rows], expected_positions)
    torch.testing.assert_close(
        scalar_first_positions[valid_rows], expected_scalar_positions
    )

    compressor_state_slots = torch.tensor(
        [-1, -1, -1, 5, 6, 7, 4, -1, -1, 11, 8, 9, 10],
        dtype=torch.int64,
        device="cuda",
    )
    qsa_ops.qsa_store_cache_rows(
        compressor_state_cache, compressor_state_slots, raw_keys
    )
    qsa_ops.qsa_store_cache_rows(rope_cache, compressor_state_slots, raw_positions)
    for request, positions, block in ((0, range(5, 9), 1), (1, range(7, 11), 2)):
        for position in positions:
            torch.testing.assert_close(
                compressor_state_cache[block, position % 4, 0],
                key_row(request, position).to(device="cuda", dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                rope_cache[block, position % 4, 0],
                position_row(request, position).to("cuda"),
            )


@pytest.mark.parametrize(
    "rows,seq_len,dtype,heads,topk,ratio,enabled,expected",
    [
        (4096, 65536, torch.bfloat16, 4, 2048, 4, True, True),
        (8192, 131072, torch.bfloat16, 4, 2048, 4, True, True),
        (799, 131072, torch.bfloat16, 4, 2048, 4, True, False),
        (4095, 65536, torch.bfloat16, 4, 2048, 4, True, False),
        (4096, 65535, torch.bfloat16, 4, 2048, 4, True, False),
        (8192, 131072, torch.float8_e4m3fn, 4, 2048, 4, True, False),
        (8192, 131072, torch.bfloat16, 8, 2048, 4, True, False),
        (8192, 131072, torch.bfloat16, 4, 1024, 4, True, False),
        (8192, 131072, torch.bfloat16, 4, 2048, 2, True, False),
        (8192, 131072, torch.bfloat16, 4, 2048, 4, False, False),
    ],
)
def test_qsa_tp_prefill_keeps_unmeasured_workloads_replicated(
    rows, seq_len, dtype, heads, topk, ratio, enabled, expected
) -> None:
    q = torch.empty((rows, heads, 128), dtype=dtype, device="meta")
    assert (
        qsa_indexer._use_tp_prefill_sharding(enabled, q, seq_len, topk, ratio)
        is expected
    )


@pytest.mark.parametrize(
    "tp,dcp,pcp,graph,disabled_env",
    [
        (4, 1, 1, "PIECEWISE", None),
        (1, 1, 1, "PIECEWISE", None),
        (2, 1, 1, "PIECEWISE", None),
        (8, 1, 1, "PIECEWISE", None),
        (16, 1, 1, "PIECEWISE", None),
        (4, 2, 1, "PIECEWISE", None),
        (4, 1, 2, "PIECEWISE", None),
        (4, 1, 1, "FULL", None),
        (4, 1, 1, "PIECEWISE", "VLLM_DISABLE_PYNCCL"),
        (4, 1, 1, "PIECEWISE", "VLLM_USE_NCCL_SYMM_MEM"),
        (4, 1, 1, "PIECEWISE", "VLLM_BATCH_INVARIANT"),
    ],
)
def test_qsa_tp_prefill_configuration_fallbacks(
    monkeypatch, tp, dcp, pcp, graph, disabled_env
) -> None:
    from vllm.config import CompilationConfig, ParallelConfig, VllmConfig
    from vllm.config.compilation import CUDAGraphMode

    for name in (
        "VLLM_DISABLE_PYNCCL",
        "VLLM_USE_NCCL_SYMM_MEM",
        "VLLM_BATCH_INVARIANT",
    ):
        monkeypatch.setenv(name, "1" if name == disabled_env else "0")
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            distributed_executor_backend="mp",
        ),
        compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode[graph]),
    )
    expected = (
        current_platform.is_cuda()
        and current_platform.is_device_capability(90)
        and tp in (4, 8)
        and (dcp, pcp, graph, disabled_env) == (1, 1, "PIECEWISE", None)
    )
    assert qsa_indexer._tp_prefill_sharding_supported(config) is expected


@pytest.mark.parametrize("nodes,backend", [(2, "mp"), (1, "external_launcher")])
def test_qsa_tp_prefill_retains_unmeasured_topologies(monkeypatch, nodes, backend):
    from vllm.config import ParallelConfig, VllmConfig

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=4,
            nnodes=nodes,
            distributed_executor_backend=backend,
        ),
    )
    assert not qsa_indexer._tp_prefill_sharding_supported(config)


@requires_qsa_kernels
@pytest.mark.parametrize("fp8", [False, True])
def test_qsa_short_query_graph_ignores_stale_selection_tail(fp8: bool) -> None:
    """Warmup covers the H20 launch; shrinking graph counts ignores old indices."""
    from vllm.triton_utils import triton

    torch.manual_seed(617)
    q = torch.randn(3, 6, 256, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    packed = torch.randn(2, 1600, 1, 512, device="cuda", dtype=q.dtype)
    if fp8:
        packed = packed.to(torch.float8_e4m3fn)
    keys, values = packed.split(256, dim=-1)
    table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    requests = torch.zeros(3, device="cuda", dtype=torch.int32)
    indices = torch.empty((3, 66), device="cuda", dtype=torch.int32)
    indices[:, :-1] = torch.arange(65, device="cuda")
    indices[:, -1] = 65
    out = torch.empty_like(q)
    k_scale, v_scale = (0.5, 2.0) if fp8 else (1.0, 1.0)
    warm_cache = packed.view(torch.uint8) if fp8 else packed
    qsa_ops.warmup_qsa_sparse_paged_attention(
        warm_cache.transpose(1, 2), table, num_query_heads=6, selection_width=65
    )

    def invoke():
        return qsa_ops.qsa_sparse_paged_attention(
            q,
            keys,
            values,
            indices,
            table,
            requests,
            use_prefill_config=False,
            out=out,
            output_gate=gate,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def fail_compile(**kwargs):
        pytest.fail(f"QSA compiled after warmup: {kwargs.get('fn')}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(triton.knobs.runtime, "jit_post_compile_hook", fail_compile)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            invoke()
        for count in (65, 17, 0, 65):
            indices[:, -1] = count
            wanted_indices = indices[:, :-1].clone()
            wanted_indices[:, count:] = -1
            expected = _qsa_sparse_paged_attention_reference(
                q,
                keys,
                values,
                wanted_indices,
                table,
                requests,
                256**-0.5,
                k_scale,
                v_scale,
            ) * torch.sigmoid(gate.float())
            graph.replay()
            torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


@requires_qsa_kernels
@pytest.mark.parametrize("num_requests", [1, 2])
@pytest.mark.parametrize("query_offset", [0, 1])
def test_qsa_fp8_indexer_keeps_visible_tails_and_offset_fallback(
    num_requests: int, query_offset: int
) -> None:
    """The H20 scorer handles alignment tails; offset windows keep the old path."""
    torch.manual_seed(617)
    rows, width = 17, 800
    q = torch.randn(rows, 4, 128, device="cuda").to(torch.float8_e4m3fn)
    cache = torch.randn(num_requests * 2, 400, 1, 128, device="cuda").to(
        torch.float8_e4m3fn
    )
    table = torch.arange(num_requests * 2, device="cuda", dtype=torch.int32).view(
        num_requests, 2
    )
    starts = [0, rows] if num_requests == 1 else [0, 5, rows]
    query_start_loc = torch.tensor(starts, device="cuda", dtype=torch.int32)
    visible = torch.tensor(
        [0, 7, 8, 9, 17, 31, 32, 33, 399, 400, 401, 511, 512, 513, 798, 799, 800],
        device="cuda",
        dtype=torch.int32,
    )
    count = rows - query_offset
    workspace = torch.full((count * width,), torch.nan, device="cuda")
    actual = qsa_indexer_ops._prefill_logits(
        q,
        cache,
        table,
        query_start_loc,
        visible,
        workspace,
        max_query_len=max(b - a for a, b in zip(starts, starts[1:])),
        logits_width=width,
        query_offset=query_offset,
        num_queries=count,
    )
    expected = torch.full_like(actual, torch.nan)
    for row in range(query_offset, rows):
        request = int(num_requests == 2 and row >= 5)
        keys = cache[table[request].long(), :, 0].reshape(width, 128).float()
        scores = (q[row].float() @ keys.T).clamp_min(0).sum(0)
        live = int(visible[row])
        expected[row - query_offset, :live] = scores[:live]
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    valid = torch.isfinite(expected)
    torch.testing.assert_close(actual[valid], expected[valid], atol=2e-2, rtol=2e-2)
