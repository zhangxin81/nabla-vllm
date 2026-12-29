# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from copy import copy
from typing import Any, TypeVar

import torch
from torch import nn

from vllm import ir
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode

T = TypeVar("T", bound=nn.Module)


def compile_region(
    config: VllmConfig, tag: str, region: type[T], **region_kwargs: Any
) -> T | None:
    """Compile a pure tensor region without changing the model's capture policy."""
    cc = config.compilation_config
    if (
        not cc.compile_model_regions
        or (config.model_config is not None and config.model_config.enforce_eager)
        or os.environ.get("TORCH_COMPILE_DISABLE") == "1"
        or (cc.mode != CompilationMode.VLLM_COMPILE and not cc.use_breakable_cudagraph)
    ):
        return None

    local_config = copy(config)
    local_cc = copy(cc)
    local_cc.mode = CompilationMode.VLLM_COMPILE
    local_cc.cudagraph_mode = CUDAGraphMode.NONE  # The runner owns capture.
    local_cc.use_breakable_cudagraph = False
    local_cc.traced_files = set()
    local_config.compilation_config = local_cc
    with set_current_vllm_config(local_config), set_model_tag(tag):
        return region(vllm_config=local_config, **region_kwargs)


@support_torch_compile(use_aot_compile=False, preserve_precision_casts=True)
class PLEResidual(nn.Module):
    def forward(
        self, gated: torch.Tensor, conv: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        # Keep the rounding point of the original two residual additions.
        first = (gated.float() + conv.float()).to(gated.dtype)
        return (first.float() + residual.float()).to(gated.dtype)


@support_torch_compile(
    dynamic_arg_dims={"streams": 0, "mix": 0},
    use_aot_compile=False,
    preserve_precision_casts=True,
)
class CollapseRMSNorm(nn.Module):
    def __init__(self, *, round_before_weight: bool) -> None:
        super().__init__()
        self.round_before_weight = round_before_weight

    def forward(
        self,
        streams: torch.Tensor,
        mix: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        merged = (streams.float() * mix.unsqueeze(-1)).sum(1)
        # The standalone collapse stores BF16 before the norm reads it.
        x = merged.to(streams.dtype).float()
        normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        if self.round_before_weight:
            normalized = normalized.to(weight.dtype)
        return (normalized * weight).to(streams.dtype)


def compile_collapse_norm(
    config: VllmConfig, weight: torch.Tensor, eps: float
) -> CollapseRMSNorm | None:
    if not config.compilation_config.compile_model_regions:
        return None
    # The eager backend owns the rounding point. Breakable CUDA graphs
    # normally pick vllm_c, which multiplies the weight in FP32.
    collapsed = torch.empty((1, weight.numel()), dtype=torch.bfloat16, device="meta")
    provider = ir.ops.rms_norm.dispatch(collapsed, weight, eps).provider
    if provider not in ("native", "vllm_c"):
        return None
    return compile_region(
        config,
        f"deepseek_v41_collapse_norm_{provider}",
        CollapseRMSNorm,
        round_before_weight=provider == "native",
    )
