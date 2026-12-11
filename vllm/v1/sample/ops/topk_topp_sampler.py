# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import functools
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm import envs
from vllm.config.model import PROCESSED_LOGPROBS_MODES, LogprobsMode
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import HAS_TRITON
from vllm.utils.flashinfer import has_flashinfer

if HAS_TRITON:
    from vllm.v1.sample.ops import topk_topp_qrita, topk_topp_triton

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# The exact kernel keeps up to 256 logits per row through its levels and sends a larger
# top-k to its histogram rounds, which take a slow path (6 to 10 ms per call on an H100)
# when the k-th best logit of a row lies hundreds of nats below the row max, after the
# temperature scaling. On 13 batches of real logits of the model measured (vocab 248320,
# 90 to 465 rows) that slow path is on for 6 batches at a temperature of 0.13, for at
# most 2 of them from 0.135 up to 0.1425, and for none at 0.145 and above. The Qrita
# kernel takes 0.8 to 3.9 ms whatever the temperature. At 0.13 and below it has the
# lower mean (2.0 ms against 3.4 ms) and maximum (3.8 ms against 10.2 ms); from 0.135
# to 0.1425 the exact kernel has the lower mean and median (1.4 to 1.6 ms and 0.9 ms
# against 2.0 ms and 1.9 ms) although its maximum is higher on the batches that take
# the slow path; at 0.145 and above the exact kernel is 1.5 to 2.8 times faster than the
# Qrita kernel on every batch. So a batch with a top-k above 256 takes the Qrita kernel
# for its top-k below the crossover temperature measured for its vocab, and the exact
# kernel for every other batch. A vocab that was not measured keeps the wider margin of
# 0.2, which covers a row whose k-th logit lies up to about 50 nats below its max.
QRITA_MIN_TOP_K = 257
QRITA_MAX_TEMPERATURE = 0.2
QRITA_MAX_TEMPERATURE_MEASURED = {248320: 0.132}


class TopKTopPRoute(enum.IntEnum):
    """The kernel calls that mask the top-k and top-p of a batch."""

    EXACT = enum.auto()  # one call of the exact kernel
    QRITA = (
        enum.auto()
    )  # the Qrita kernel for the top-k, then the exact kernel for a top-p


@functools.lru_cache(maxsize=1)
def _route_measured() -> bool:
    """Whether this is a GPU the kernels were compared on: an SM90 GPU with 132
    SMs (H100)."""
    return (
        current_platform.is_device_capability(90)
        and current_platform.num_compute_units() == 132
    )


def route_top_k_top_p(
    top_k: np.ndarray, top_p: np.ndarray, temperature: np.ndarray, vocab_size: int
) -> TopKTopPRoute:
    """The route for a batch with the per-row `top_k`, `top_p` and `temperature`
    (one entry per row): QRITA when a row has a top-k above 256, below the vocab
    size, and a temperature above 0 and below the crossover temperature of its
    vocab (`QRITA_MAX_TEMPERATURE` for a vocab that was not measured), and EXACT
    for every other batch."""
    if not _route_measured():
        return TopKTopPRoute.EXACT
    max_temperature = QRITA_MAX_TEMPERATURE_MEASURED.get(
        vocab_size, QRITA_MAX_TEMPERATURE
    )
    cold_large_k = (
        (top_k >= QRITA_MIN_TOP_K)
        & (top_k < vocab_size)
        & (temperature > 0.0)
        & (temperature < max_temperature)
    )
    if np.any(cold_large_k):
        return TopKTopPRoute.QRITA
    return TopKTopPRoute.EXACT


def register_top_k_top_p_warmups() -> None:
    """Register every native accelerator sampling kernel used at runtime."""
    if HAS_TRITON:
        topk_topp_triton.register_warmups()
        topk_topp_qrita._topk_topp.register_warmup()


def maybe_reserve_topk_topp_workspace(
    vllm_config: "VllmConfig", device: torch.device, vocab_size: int
) -> None:
    """Spec-decode verification filters 1 + K rows per request, more than the dummy
    sampler run does, so allocate the Triton filter's workspace for them while
    memory profiling counts it."""
    if not HAS_TRITON:
        return
    if not topk_topp_triton.is_supported(vocab_size):
        return
    topk_topp_qrita.reserve_buffer(device, vocab_size)
    spec = vllm_config.speculative_config
    if spec is None:
        return
    scheduler = vllm_config.scheduler_config
    rows_per_req = 1 + spec.num_speculative_tokens
    rows = min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * rows_per_req)
    topk_topp_triton.reserve_workspace(device, rows, vocab_size)


def _flashinfer_jit_unsupported_reason(capability: DeviceCapability) -> str | None:
    """Return why FlashInfer JIT codegen cannot target the current GPU, or
    None if it can.

    FlashInfer swallows arch-detection errors when building its compilation
    context (e.g. SM 12.x with a CUDA toolkit older than 12.9), leaving an
    empty target-arch set that makes every JIT spec fail with a misleading
    "requires sm75 or higher" error at first use — killing the engine during
    startup profiling (https://github.com/vllm-project/vllm/issues/42393).
    """
    try:
        from flashinfer.jit.core import check_cuda_arch
    except ImportError:
        return None
    try:
        check_cuda_arch()
        return None
    except RuntimeError as e:
        reason = str(e)
    try:
        # Re-derive the real error that FlashInfer swallowed during arch
        # detection, e.g. "SM 12.x requires CUDA >= 12.9".
        from flashinfer.compilation_context import CompilationContext

        CompilationContext._normalize_cuda_arch(capability.major, capability.minor)
    except RuntimeError as e:
        reason = str(e)
    except Exception:
        # FlashInfer internals changed; keep the original error message.
        pass
    return reason


def flashinfer_sampler_supported() -> bool:
    """Decide whether FlashInfer's top-p/top-k sampler can be used.

    Returns False (with appropriate logging) when `VLLM_USE_FLASHINFER_SAMPLER`
    is 0, when the platform isn't CUDA, when the GPU's compute capability is
    unsupported, when the GPU has 16 or fewer SMs, or when FlashInfer cannot
    JIT-compile for the current GPU/CUDA toolchain. Raises `RuntimeError` if
    the user explicitly opted in via the env var but FlashInfer is unavailable.

    Assumes flashinfer is installed, as guaranteed by `requirements/cuda.txt`;
    otherwise importing the FlashInfer backend below raises `ImportError`.

    Note: callers must additionally ensure `logprobs_mode` doesn't require
    post-top-k/top-p logits/logprobs for any request whose logprobs will be
    returned in this step, since FlashInfer doesn't expose those.
    """
    if not current_platform.is_cuda():
        return False
    if not envs.VLLM_USE_FLASHINFER_SAMPLER:
        logger.info_once(
            "FlashInfer top-p/top-k sampling disabled via "
            "VLLM_USE_FLASHINFER_SAMPLER=0."
        )
        return False
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend

    capability = current_platform.get_device_capability()
    assert capability is not None
    unsupported_reason: str | None = None
    if not has_flashinfer():
        unsupported_reason = "FlashInfer kernels are disabled"
    elif not FlashInferBackend.supports_compute_capability(capability):
        unsupported_reason = (
            f"unsupported compute capability {capability.as_version_str()}"
        )
    elif (
        num_sms := current_platform.num_compute_units(
            torch.accelerator.current_device_index()
        )
    ) <= 16:
        # FlashInfer 0.7+ rejects multi-CTA top-k masking on <=16 SMs because
        # its cross-CTA software barrier cannot guarantee forward progress.
        unsupported_reason = (
            f"top-k masking requires more than 16 SMs; device has {num_sms}"
        )
    else:
        unsupported_reason = _flashinfer_jit_unsupported_reason(capability)

    if unsupported_reason is None:
        logger.info_once("Using FlashInfer for top-p & top-k sampling.", scope="global")
        return True
    if envs.is_set("VLLM_USE_FLASHINFER_SAMPLER"):
        raise RuntimeError(
            f"FlashInfer top-p/top-k sampling unavailable: {unsupported_reason}. "
            "Unset VLLM_USE_FLASHINFER_SAMPLER=1."
        )
    logger.warning_once(
        "FlashInfer top-p/top-k sampling unavailable: %s; falling back. "
        "Set VLLM_USE_FLASHINFER_SAMPLER=0 to silence.",
        unsupported_reason,
    )
    return False


def xpu_sampler_supported() -> bool:
    """Decide whether the fused XPU top-k/top-p sampler kernel can be used.

    Returns False (with appropriate logging) when the platform isn't XPU, when
    `VLLM_XPU_USE_SAMPLER_KERNEL` is 0.

    Note: callers must additionally ensure no request needs a per-request seed
    or greedy sampling, since the kernel draws from the device's default
    generator and always samples randomly.
    """
    if not current_platform.is_xpu():
        return False
    if not envs.VLLM_XPU_USE_SAMPLER_KERNEL:
        logger.info_once(
            "Fused XPU top-p/top-k sampling disabled via VLLM_XPU_USE_SAMPLER_KERNEL=0."
        )
        return False

    logger.info_once("Using the fused XPU kernel for top-p & top-k sampling.")
    return True


def xpu_sample(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    logprobs_mode: LogprobsMode = "raw_logprobs",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample from the logits using the fused XPU top-k/top-p kernel.

    Statistically equivalent to top-k/top-p filtering followed by weighted random
    sampling, but avoids sorting the vocab and never materializes the probability
    tensor. The noise comes from the
    device's default generator, so per-request generators aren't supported.

    Returns the sampled token ids and, for processed logprobs modes, the
    post-top-k/top-p logits (or logprobs); otherwise None.
    """
    logits = logits.to(dtype=torch.float32).contiguous()
    sampled = torch.empty(logits.shape[0], dtype=torch.int64, device=logits.device)
    logits_to_return = (
        torch.empty_like(logits) if logprobs_mode in PROCESSED_LOGPROBS_MODES else None
    )

    generator = torch.xpu.default_generators[logits.device.index]
    state = generator.get_state()
    seed, offset = state.view(torch.int64).tolist()
    seeds = torch.tensor([seed, offset], dtype=torch.int64, device="cpu")
    # The XPU kernel expects k as int64 (Long), but the input batch
    # stores top_k as int32. Cast here to avoid dtype mismatch.
    if k is not None:
        k = k.to(torch.int64)
    torch.ops.vllm.xpu_topk_topp_sampler(
        sampled, logits_to_return, logits, k, p, logprobs_mode, seeds
    )
    # The custom XPU sampler kernel consumes RNG values internally, so advance
    # the default generator's offset to keep future draws deterministic.
    # pytorch: offset must be multiple of 4
    offset = (offset + logits.numel() + 3) // 4 * 4
    state.view(torch.int64)[1] = offset
    generator.set_state(state)
    return sampled, logits_to_return


def apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    route: TopKTopPRoute = TopKTopPRoute.EXACT,
) -> torch.Tensor:
    """Apply top-k and/or top-p masking to logits.

    `route` must come from `route_top_k_top_p` for this batch.
    """
    if p is None and k is None:
        return logits

    if HAS_TRITON and topk_topp_triton.is_supported(logits.shape[-1]):
        if route == TopKTopPRoute.QRITA and k is not None:
            # The Qrita kernel is at times off the reference cut of a top-p, so it
            # masks only the top-k; the exact kernel then masks the top-p.
            logits = topk_topp_qrita.apply_top_k_top_p_triton(
                logits, k, None, has_topp_only_rows=False
            )
            if p is None:
                return logits
            return topk_topp_triton.apply_top_k_top_p_triton(logits, None, p)
        return topk_topp_triton.apply_top_k_top_p_triton(logits, k, p)

    if current_platform.is_cpu() and current_platform.get_cpu_architecture() in (
        CpuArchEnum.ARM,
        CpuArchEnum.POWERPC,
        CpuArchEnum.S390X,
    ):
        return apply_top_k_top_p_cpu(logits, k, p)

    is_cpu = current_platform.is_cpu()
    return apply_top_k_top_p_pytorch(logits, k, p, allow_cpu_sync=is_cpu)


def apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    allow_cpu_sync: bool = False,
) -> torch.Tensor:
    """Apply top-k and top-p masks to the logits.

    If a top-p is used, this function will sort the logits tensor,
    which can be slow for large batches.

    The logits tensor may be updated in-place.
    """
    if p is None:
        if k is None:
            return logits

        if allow_cpu_sync:
            # Avoid sorting vocab for top-k only case.
            return apply_top_k_only(logits, k)

    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)

    if k is not None:
        # Apply top-k.
        top_k_mask = logits_sort.size(1) - k.to(torch.long)  # shape: B
        # Get all the top_k values.
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

    if p is not None:
        # Apply top-p.
        probs_sort = logits_sort.softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        # at least one
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

    # Re-sort the probabilities.
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def apply_top_k_only(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Apply top-k mask to the logits.

    This implementation doesn't involve sorting the entire vocab.
    Note however that it involves a GPU->CPU sync which can be detrimental for
    async scheduling performance.

    The logits tensor may be updated in-place.
    """
    no_top_k_mask = k == logits.shape[1]
    # Set non-top-k rows to 1 so that we can gather.
    k = k.masked_fill(no_top_k_mask, 1)
    max_top_k = k.max()
    # topk.values tensor has shape [batch_size, max_top_k].
    # Convert top k to 0-based index in range [0, max_top_k).
    k_index = k.sub_(1).unsqueeze(1)
    top_k_mask = logits.topk(max_top_k, dim=1).values.gather(1, k_index.long())
    # Handle non-topk rows.
    top_k_mask.masked_fill_(no_top_k_mask.unsqueeze(1), -float("inf"))
    return logits.masked_fill_(logits < top_k_mask, -float("inf"))


def apply_top_k_top_p_cpu(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """CPU-optimized top-k + top-p. Uses C++ ternary-search kernels."""
    from vllm._cpu_ops import cpu_topk_sampling as _cpu_topk_sampling_op
    from vllm._cpu_ops import (
        cpu_topk_topp_sampling as _cpu_topk_topp_sampling_op,
    )
    from vllm._cpu_ops import cpu_topp_sampling as _cpu_topp_sampling_op

    if p is None and k is None:
        return logits

    if k is not None:
        # k=0 is not valid; callers use k=vocab_size to disable top-k.
        assert (k > 0).all(), (
            "k values must be > 0; use k=vocab_size to disable top-k filtering"
        )
        k = k.to(torch.int32).contiguous()

    if p is not None:
        p = p.float().contiguous()

    if p is None:
        logits = logits.contiguous()
        _cpu_topk_sampling_op(logits, k)
        return logits

    if k is None:
        logits = logits.contiguous()
        _cpu_topp_sampling_op(logits, p)
        return logits

    # Joint k+p path.
    logits = logits.contiguous()
    _cpu_topk_topp_sampling_op(logits, k, p)
    return logits


def flashinfer_sample(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    generators: dict[int, torch.Generator] = {},  # noqa
) -> torch.Tensor:
    """Sample from the logits using FlashInfer.

    Statistically, this function is equivalent to top-k/top-p filtering followed by
    weighted random sampling. However, this function is faster because it avoids
    sorting the logits tensor via rejection sampling.
    """
    import flashinfer

    assert not (k is None and p is None)
    if k is None:
        # Top-p only.
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        next_token_ids = flashinfer.sampling.top_p_sampling_from_probs(
            probs, p, deterministic=True
        )
    elif p is None:
        # Top-k only.
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        next_token_ids = flashinfer.sampling.top_k_sampling_from_probs(
            probs, k, deterministic=True
        )
    else:
        # Both top-k and top-p.
        next_token_ids = flashinfer.sampling.top_k_top_p_sampling_from_logits(
            logits, k, p, deterministic=True
        )

    return next_token_ids.view(-1)
