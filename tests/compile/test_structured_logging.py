# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from unittest.mock import patch

import pytest
import regex as re
import torch
from torch import nn

import tests.compile.silly_attention  # noqa
from vllm.compilation.backends import CompilerManager
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
)
from vllm.config.scheduler import SchedulerConfig
from vllm.config.utils import Range
from vllm.forward_context import set_forward_context
from vllm.platforms import current_platform

MLP_SIZE = 64
DEVICE_TYPE = current_platform.device_type


@pytest.fixture(autouse=True, scope="module")
def reset_default_device():
    """Tests here set the default device and leave it set, as they always
    have, so later tests in this file run on it. Reset it when the file ends,
    so other files run in the same pytest start from the default device."""
    yield
    torch.set_default_device(None)


@support_torch_compile
class SimpleModel(nn.Module):
    """A simple model with a splitting op for piecewise compilation."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + x
        attn_output = torch.empty_like(x)
        torch.ops.silly.attention(x, x, x, attn_output)
        x = attn_output * 2
        return x


class TraceStructuredCapture:
    """Captures trace_structured calls for testing."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, event_type: str, metadata_fn=None, payload_fn=None, **kwargs):
        """Capture a trace_structured call."""
        metadata = metadata_fn() if metadata_fn else {}
        payload = (
            json.loads(payload_fn())
            if payload_fn and metadata.get("encoding") == "json"
            else None
        )
        self.calls.append(
            {
                "event_type": event_type,
                "metadata": metadata,
                "payload": payload,
            }
        )

    def get(self, event_type: str, name_pattern: str) -> list[dict]:
        """Get all calls with the given event type and name matching pattern.

        Args:
            event_type: The event type to filter by (e.g., "artifact", "graph_dump")
            name_pattern: Regex pattern to match against the artifact name

        """
        regex = re.compile(name_pattern)
        return [
            c
            for c in self.calls
            if c["event_type"] == event_type
            and regex.fullmatch(c.get("metadata", {}).get("name", ""))
        ]


def test_vllm_compile_result_reports_backend_and_range(tmp_path):
    """A backend invocation records its range and returns a usable graph."""
    capture = TraceStructuredCapture()
    config = CompilationConfig(backend="eager")
    manager = CompilerManager(config, use_aot_compile=False)
    manager.initialize_cache(str(tmp_path), prefix="decoder")
    graph = torch.fx.symbolic_trace(nn.ReLU())
    inputs = [torch.tensor([-1, 0, 2])]

    with patch("vllm.compilation.backends.trace_structured", capture):
        compiled = manager.compile(graph, inputs, {}, config, Range(3, 3))
    torch.testing.assert_close(compiled(*inputs), torch.tensor([0, 0, 2]))

    (result,) = capture.get("artifact", "vllm_piecewise_compile_result")
    payload = result["payload"]
    assert payload.pop("duration_ms") >= 0
    assert payload == {
        "prefix": "decoder",
        "backend": "eager",
        "piecewise_index": 0,
        "compile_range_start": 3,
        "compile_range_end": 3,
        "source": "backend",
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vllm_structured_logging_artifacts(use_fresh_inductor_cache):
    """Test that all expected vLLM artifacts are logged during compilation."""
    torch.set_default_device(DEVICE_TYPE)

    capture = TraceStructuredCapture()

    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            compile_sizes=[4, 8],
            cudagraph_capture_sizes=[4],
            splitting_ops=["silly::attention"],
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_model_len=8192,
            is_encoder_decoder=False,
        ),
    )

    # Patch trace_structured to capture calls
    with (
        patch("vllm.compilation.backends.trace_structured", capture),
        patch("vllm.compilation.piecewise_backend.trace_structured", capture),
        set_current_vllm_config(vllm_config),
    ):
        model = SimpleModel(vllm_config=vllm_config, prefix="test")
        with set_forward_context({}, vllm_config=vllm_config):
            model(torch.randn(8, MLP_SIZE))

    config_artifacts = capture.get("artifact", "vllm_compilation_config")
    assert len(config_artifacts) == 1, (
        f"Expected 1 vllm_compilation_config, got {len(config_artifacts)}"
    )
    vllm_piecewise_split_graph = capture.get("graph_dump", "vllm_piecewise_split_graph")
    assert len(vllm_piecewise_split_graph) == 1, (
        "Expected 1 toplevel piecewise split graph, "
        f"got {len(vllm_piecewise_split_graph)}"
    )
    compile_start_artifacts = capture.get("artifact", "vllm_piecewise_compile_start")
    assert len(compile_start_artifacts) == 6, (
        "Expected 6 vllm_piecewise_compile_start "
        "(2 subgraphs x 3 ranges each: dynamic + two compile sizes), "
        f"got {len(compile_start_artifacts)}"
    )
    single_sizes = [
        event["payload"]
        for event in compile_start_artifacts
        if event["payload"]["is_single_size"]
    ]
    assert sorted(
        (event["compile_range_start"], event["is_cudagraph_capture_size"])
        for event in single_sizes
    ) == [(4, True), (4, True), (8, False), (8, False)]

    def range_keys(events):
        return [
            tuple(
                event["payload"][key]
                for key in (
                    "prefix",
                    "piecewise_index",
                    "compile_range_start",
                    "compile_range_end",
                )
            )
            for event in events
        ]

    compile_results = capture.get("artifact", "vllm_piecewise_compile_result")
    assert range_keys(compile_results) == range_keys(compile_start_artifacts)
    submod_dumps = capture.get("graph_dump", r"vllm_submod_.*")
    assert len(submod_dumps) == 2, (
        "Expected 2 submods (one before attention, one after attention), "
        f"got {len(submod_dumps)}"
    )
