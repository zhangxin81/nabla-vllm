# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ScaledMM kernel selection logic (CPU-only).

Run `pytest tests/kernels/quantization/test_scaled_mm_kernel_selection.py`.
"""

from abc import ABC
from unittest.mock import patch

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_KERNELS,
    _POSSIBLE_NVFP4_KERNELS,
    ChannelWiseTorchFP8ScaledMMLinearKernel,
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
    HummingFP8ScaledMMLinearKernel,
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
    MarlinFP8ScaledMMLinearKernel,
    PerTensorTorchFP8ScaledMMLinearKernel,
    ScaledMMLinearKernel,
    _get_linear_backend,
    _resolve_backend_kernels,
    init_fp8_linear_kernel,
    init_int8_linear_kernel,
    register_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.humming import prioritize_humming
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.platforms import PlatformEnum

pytestmark = pytest.mark.cpu_test


def test_auto_linear_backend_is_unchanged_without_overrides():
    kernels: list[type] = [object]
    quantizations = (
        "fp8_block_w8a8",
        "fp8_w8a8",
        "int8_w8a8",
        "mixed_precision",
        "mxfp8",
        "mxfp4",
        "mxfp6",
        "w8a16_fp8",
        "nvfp4_w4a4",
        "nvfp4_w4a16",
    )
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))

    with set_current_vllm_config(config):
        for quantization in quantizations:
            assert _get_linear_backend(quantization=quantization) == "auto"
            assert (
                _resolve_backend_kernels(kernels, "test", quantization=quantization)
                is kernels
            )


def test_linear_backend_override_is_quantization_specific():
    config = VllmConfig(
        kernel_config=KernelConfig(
            linear_backend="cutlass",
            linear_backend_per_quant={"nvfp4_w4a16": "humming"},
        )
    )

    with set_current_vllm_config(config):
        assert _get_linear_backend(quantization="nvfp4_w4a16") == "humming"
        assert _get_linear_backend(quantization="nvfp4_w4a4") == "cutlass"
        assert _get_linear_backend(quantization="fp8_w8a8") == "cutlass"


@pytest.mark.parametrize("strict", [False, True])
@patch.object(HummingFP8ScaledMMLinearKernel, "is_supported", return_value=(True, None))
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_fp8_linear_backend_override(platform_mock, _, monkeypatch, strict):
    """Humming FP8 linear is weight-only, so it runs W8A8 layers as W8A16
    unless VLLM_STRICT_QUANT_SCHEME forbids that."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    platform_mock._enum = PlatformEnum.CUDA
    config = VllmConfig(
        kernel_config=KernelConfig(
            linear_backend="cutlass",
            linear_backend_per_quant={"fp8_w8a8": "humming"},
        )
    )

    def init_kernel():
        return init_fp8_linear_kernel(
            activation_quant_key=kFp8StaticTensorSym,
            weight_quant_key=kFp8StaticTensorSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(128, 128),
        )

    with set_current_vllm_config(config):
        if strict:
            with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
                init_kernel()
        else:
            assert type(init_kernel()) is HummingFP8ScaledMMLinearKernel


_KERNELS_BEFORE_TORCH_FP8 = (
    "FlashInferFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel,"
    "B12xTensorFP8ScaledMMLinearKernel"
)


@pytest.mark.parametrize(
    ("weight_quant_key", "activation_quant_key", "torch_kernel"),
    [
        (
            kFp8StaticTensorSym,
            kFp8StaticTensorSym,
            PerTensorTorchFP8ScaledMMLinearKernel,
        ),
        (
            kFp8StaticChannelSym,
            kFp8DynamicTokenSym,
            ChannelWiseTorchFP8ScaledMMLinearKernel,
        ),
    ],
    ids=["per_tensor", "channel_wise"],
)
@pytest.mark.parametrize(
    ("weight_shape", "torch_fits"),
    [((32, 5120), True), ((24, 5120), False), ((32, 24), False)],
    ids=str,
)
@patch.object(MarlinFP8ScaledMMLinearKernel, "is_supported", return_value=(True, None))
@patch("vllm.model_executor.kernels.linear.scaled_mm.pytorch.current_platform")
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_cuda_torch_fp8_kernels_need_dims_divisible_by_16(
    platform_mock,
    torch_platform_mock,
    _,
    default_vllm_config,
    monkeypatch,
    weight_shape,
    torch_fits,
    weight_quant_key,
    activation_quant_key,
    torch_kernel,
):
    """torch._scaled_mm on CUDA rejects N or K not divisible by 16, so such
    layers (a GDN in_proj_ba at TP4 has N=24) must fall through to the next
    kernel instead of failing at the first forward."""
    monkeypatch.setenv("VLLM_DISABLED_KERNELS", _KERNELS_BEFORE_TORCH_FP8)
    platform_mock._enum = PlatformEnum.CUDA
    torch_platform_mock.is_cpu.return_value = False
    torch_platform_mock.is_xpu.return_value = False
    torch_platform_mock.is_rocm.return_value = False
    torch_platform_mock.is_cuda.return_value = True
    torch_platform_mock.is_cuda_alike.return_value = True
    torch_platform_mock.supports_fp8.return_value = True

    kernel = init_fp8_linear_kernel(
        activation_quant_key=activation_quant_key,
        weight_quant_key=weight_quant_key,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=weight_shape,
    )

    if torch_fits:
        assert type(kernel) is torch_kernel
    else:
        # Nabla prioritizes Humming over Marlin; either way, not a torch kernel.
        assert type(kernel) in (
            HummingFP8ScaledMMLinearKernel,
            MarlinFP8ScaledMMLinearKernel,
        )


def test_is_supported_is_abstract():
    """Test that is_supported() is properly defined as abstract."""
    assert issubclass(ScaledMMLinearKernel, ABC)
    assert hasattr(ScaledMMLinearKernel, "is_supported")

    # On CPU, it should return False with a reason about requiring ROCm
    # This validates the method works correctly even on non-ROCm platforms


class OOTInt8ScaledMMLinearKernel(Int8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, c: Int8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pass


@patch("vllm.model_executor.kernels.linear.current_platform")
def test_register_oot_linear_kernel(platform_mock):
    """Test that the linear kernel registration works correctly."""
    platform_mock._enum = PlatformEnum.OOT
    register_linear_kernel(OOTInt8ScaledMMLinearKernel, PlatformEnum.OOT, "int8")

    kernel = init_int8_linear_kernel(True, True, True, "module")

    assert isinstance(kernel, OOTInt8ScaledMMLinearKernel), (
        "init_int8_linear_kernel should return an instance of the registered kernel"
    )


class OOTFp8BlockScaledMMLinearKernel(Fp8BlockScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        pass


@patch("vllm.model_executor.kernels.linear.current_platform")
def test_register_oot_fp8_block_linear_kernel(platform_mock, default_vllm_config):
    """Test that block-scaled FP8 kernel registration works correctly."""
    platform_mock._enum = PlatformEnum.OOT
    register_linear_kernel(
        OOTFp8BlockScaledMMLinearKernel, PlatformEnum.OOT, "fp8_block"
    )

    kernel = init_fp8_linear_kernel(
        activation_quant_key=kFp8Dynamic128Sym,
        weight_quant_key=kFp8Static128BlockSym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(128, 128),
    )

    assert isinstance(kernel, OOTFp8BlockScaledMMLinearKernel), (
        "init_fp8_linear_kernel should return an instance of the registered kernel"
    )


@pytest.mark.parametrize(
    "possible_kernels", [_POSSIBLE_KERNELS, _POSSIBLE_NVFP4_KERNELS]
)
def test_humming_priority_only_reorders_humming_and_marlin(possible_kernels):
    """Preferring Humming must not demote Marlin below unrelated kernels."""
    kernels = possible_kernels[PlatformEnum.CUDA]
    original = list(kernels)

    assert prioritize_humming(kernels, compute_capability=80) == original

    names = [k.__name__ for k in prioritize_humming(kernels, compute_capability=90)]
    humming = next(i for i, name in enumerate(names) if "Humming" in name)
    assert "Marlin" in names[humming + 1]
    del names[humming]
    assert names == [k.__name__ for k in original if "Humming" not in k.__name__]
    assert kernels == original
