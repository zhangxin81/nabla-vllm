# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.config.attention import AttentionConfig, HiSparseConfig
from vllm.config.cache import CacheConfig
from vllm.models.qwen4_exp.common.qsa import packed_qsa_block_size

# Qwen3.8-Flash-Next: 48 layers (36 GDN + 12 QSA), 2 KV heads of size 256,
# indexer head 128 at a 4:1 compression, FP8 KV, BF16 indexer cache.
_FLASH_NEXT_LAYER_TYPES = [
    "indexed_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)
]


def _text_config(**overrides) -> SimpleNamespace:
    values = {
        "hidden_size": 2560,
        "hc_count": 4,
        "num_hidden_layers": 48,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "layer_types": list(_FLASH_NEXT_LAYER_TYPES),
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "mtp_num_hidden_layers": 1,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _gdn_state_bytes(tp_size: int, num_spec: int) -> int:
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator,
        MambaStateShapeCalculator,
    )
    from vllm.v1.kv_cache_interface import MambaSpec

    shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp_size, 16, 48, 128, 128, 4, num_spec
    )
    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        torch.bfloat16, "auto", "float32"
    )
    return MambaSpec(shapes=shapes, dtypes=dtypes, block_size=-1).page_size_bytes


def _make_vllm_config(
    *,
    tp_size: int = 4,
    num_spec: int = 4,
    cache_dtype: str = "fp8",
    indexer_kv_dtype: str = "auto",
    block_size: int | None = 16,
    kv_cache_layout: str | None = None,
    text_config: SimpleNamespace | None = None,
) -> SimpleNamespace:
    text_cfg = text_config or _text_config()
    local_kv_heads = max(1, text_cfg.num_key_value_heads // tp_size)
    cache_config = CacheConfig(
        cache_dtype=cache_dtype,
        block_size=block_size if block_size is not None else 16,
        enable_prefix_caching=False,
        mamba_ssm_cache_dtype="float32",
    )
    if block_size is None:
        cache_config.block_size = None  # type: ignore[assignment]
    cache_config.kv_cache_layout = kv_cache_layout
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_cfg,
            dtype=torch.bfloat16,
            use_mla=False,
            architecture="Qwen4ExpForConditionalGeneration",
            get_head_size=lambda: text_cfg.head_dim,
            get_num_kv_heads=lambda _pc: local_kv_heads,
        ),
        cache_config=cache_config,
        attention_config=AttentionConfig(indexer_kv_dtype=indexer_kv_dtype),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
        ),
        speculative_config=(
            SimpleNamespace(
                method="mtp",
                num_speculative_tokens=num_spec,
                draft_model_config=None,
                draft_parallel_config=None,
            )
            if num_spec
            else None
        ),
    )


def _row_bytes(block_size: int, num_qsa: int, main_bytes: int, indexer_bytes: int):
    return (block_size // 4) * num_qsa * (main_bytes * 4 + indexer_bytes)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_packed_block_size_holds_one_gdn_cycle_per_qsa_layer(tp_size: int) -> None:
    """The QSA row fits 3 GDN states (36 GDN / 12 QSA) and not a 4th."""
    vllm_config = _make_vllm_config(tp_size=tp_size)
    gdn_bytes = _gdn_state_bytes(tp_size, num_spec=4)
    local_kv_heads = max(1, 2 // tp_size)
    main_bytes = local_kv_heads * 256 * 2
    # 13 QSA layers with MTP: 12 target + 1 draft.
    block_size = packed_qsa_block_size(
        vllm_config, main_bytes, gdn_bytes, 8, gdn_state_bytes=gdn_bytes
    )
    assert block_size is not None
    assert block_size % 8 == 0
    assert block_size % 4 == 0
    row = _row_bytes(block_size, 13, main_bytes, 128 * 2)
    assert row >= 3 * gdn_bytes
    assert row < 4 * gdn_bytes
    # One step smaller no longer fits the cycle.
    assert _row_bytes(block_size - 8, 13, main_bytes, 128 * 2) < 3 * gdn_bytes


def test_packed_block_size_on_the_h100_deployment_is_336() -> None:
    vllm_config = _make_vllm_config()
    gdn_bytes = _gdn_state_bytes(4, num_spec=4)
    assert gdn_bytes == 822_272
    assert (
        packed_qsa_block_size(vllm_config, 512, gdn_bytes, 8, gdn_state_bytes=gdn_bytes)
        == 336
    )


def test_packed_block_size_follows_the_indexer_cache_dtype() -> None:
    gdn_bytes = _gdn_state_bytes(4, num_spec=4)
    sizes = {
        dtype: packed_qsa_block_size(
            _make_vllm_config(indexer_kv_dtype=dtype),
            512,
            gdn_bytes,
            8,
            gdn_state_bytes=gdn_bytes,
        )
        for dtype in ("fp8", "bf16")
    }
    assert sizes == {"fp8": 352, "bf16": 336}


def test_packed_block_size_keeps_a_larger_user_block_size() -> None:
    gdn_bytes = _gdn_state_bytes(4, num_spec=4)
    assert (
        packed_qsa_block_size(
            _make_vllm_config(block_size=5000),
            512,
            gdn_bytes,
            8,
            gdn_state_bytes=gdn_bytes,
        )
        == 5000
    )


def test_packed_block_size_without_mtp_counts_only_target_qsa_layers() -> None:
    gdn_bytes = _gdn_state_bytes(4, num_spec=0)
    with_mtp = packed_qsa_block_size(
        _make_vllm_config(), 512, gdn_bytes, 8, gdn_state_bytes=gdn_bytes
    )
    without_mtp = packed_qsa_block_size(
        _make_vllm_config(num_spec=0),
        512,
        gdn_bytes,
        8,
        gdn_state_bytes=gdn_bytes,
    )
    # The draft's QSA layer widens the row, so fewer tokens are needed.
    assert with_mtp is not None and without_mtp is not None
    assert without_mtp > with_mtp


@pytest.mark.parametrize(
    "kwargs",
    [
        {"text_config": _text_config(indexer_n_heads=None)},
        {"text_config": _text_config(layer_types=["linear_attention"] * 48)},
        {"text_config": _text_config(layer_types=["indexed_attention"] * 12)},
        {"kv_cache_layout": "NHD"},
    ],
    ids=["no_indexer", "no_qsa", "no_gdn", "not_block_outermost"],
)
def test_packed_block_size_is_none_without_qsa_gdn_packing(kwargs: dict) -> None:
    vllm_config = _make_vllm_config(**kwargs)
    gdn_bytes = _gdn_state_bytes(4, num_spec=4)
    assert (
        packed_qsa_block_size(vllm_config, 512, gdn_bytes, 8, gdn_state_bytes=gdn_bytes)
        is None
    )


def test_packed_block_size_is_none_with_hisparse_or_skip_layers() -> None:
    gdn_bytes = _gdn_state_bytes(4, num_spec=4)
    hisparse = _make_vllm_config()
    hisparse.attention_config.hisparse_config = HiSparseConfig()
    skip = _make_vllm_config()
    skip.cache_config.kv_cache_dtype_skip_layers = ["3"]
    for vllm_config in (hisparse, skip):
        assert (
            packed_qsa_block_size(
                vllm_config, 512, gdn_bytes, 8, gdn_state_bytes=gdn_bytes
            )
            is None
        )


def test_qwen4_exp_models_expose_get_packed_hybrid_block_size() -> None:
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )

    vllm_config = _make_vllm_config()
    gdn_bytes = _gdn_state_bytes(4, num_spec=4)
    causal = Qwen4ExpForCausalLM.get_packed_hybrid_block_size(
        vllm_config, 512, gdn_bytes, 8
    )
    conditional = Qwen4ExpForConditionalGeneration.get_packed_hybrid_block_size(
        vllm_config, 512, gdn_bytes, 8
    )
    assert causal == conditional == 336


def test_align_hybrid_block_size_uses_the_packed_row(monkeypatch) -> None:
    """`_align_hybrid_block_size` leaves the Mamba page unpadded."""
    import vllm.config.vllm as vllm_config_mod
    import vllm.model_executor.layers.mamba.abstract as mamba_abstract
    from vllm.model_executor.models import ModelRegistry
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend
    from vllm.platforms.interface import Platform
    from vllm.v1.attention.backend import MultipleOf

    vllm_config = _make_vllm_config()
    indexer_backend = SimpleNamespace(
        get_supported_kernel_block_sizes=lambda: [MultipleOf(8)]
    )
    monkeypatch.setattr(
        ModelRegistry,
        "resolve_model_cls",
        lambda *a, **k: (Qwen4ExpForConditionalGeneration, None),
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: nullcontext()
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _: [Qwen4ExpQSABackend, indexer_backend]),
    )
    monkeypatch.setattr(
        mamba_abstract, "get_mamba_prefill_checkpoint_alignment", lambda _: 1
    )

    Platform._align_hybrid_block_size(vllm_config, Qwen4ExpQSABackend)

    assert vllm_config.cache_config.block_size == 336
    assert vllm_config.cache_config.mamba_page_size_padded is None
