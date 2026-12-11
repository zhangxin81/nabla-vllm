# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`DeepseekV4Model.load_weights` with an expert tensor that no mapping binds."""

import pytest
import torch

from vllm.models.deepseek_v4.nvidia import model as dsv4_model

PARAM_NAME = "layers.0.ffn.experts.w13_weight"
# `make_deepseek_v4_expert_params_mapping` maps "experts.<id>.w1." to
# "experts.w13_", so this checkpoint tensor loads `PARAM_NAME` of expert 0.
EXPERT_W1 = "layers.0.ffn.experts.0.w1.weight"


class _Loader:
    def __init__(self, success):
        self.success = success
        self.calls = []

    def __call__(
        self,
        param,
        loaded_weight,
        name,
        shard_id,
        expert_id,
        return_success,
    ):
        self.calls.append((name, shard_id, expert_id))
        return self.success


class _Model:
    """What `load_weights` reads before its expert branch."""

    def __init__(self, param):
        self._params = {PARAM_NAME: param}
        self.quant_config = None
        self.use_sequence_parallel = False

    def named_parameters(self):
        return iter(self._params.items())

    def get_expert_mapping(self):
        return [("experts.w13_", "experts.0.w1.", 0, "w1")]


def _load(monkeypatch, success, weights):
    monkeypatch.setattr(
        dsv4_model, "is_pp_missing_parameter", lambda name, model: False
    )
    param = torch.nn.Parameter(torch.zeros(2, 2))
    param.weight_loader = _Loader(success)
    model = _Model(param)
    loaded = dsv4_model.DeepseekV4Model.load_weights(model, weights)
    return loaded, param.weight_loader.calls


def test_expert_tensor_no_mapping_binds_is_skipped(monkeypatch):
    """A tensor whose name matches no expert mapping is not this rank's: the
    loader skips it instead of failing on the unbound mapped name."""
    loaded, calls = _load(
        monkeypatch,
        success=True,
        weights=[
            ("layers.0.ffn.experts.tq_packed", torch.zeros(2, 2)),
            (EXPERT_W1, torch.ones(2, 2)),
        ],
    )
    assert loaded == {PARAM_NAME}
    assert calls == [(PARAM_NAME, "w1", 0)]


def test_expert_tensor_no_rank_loads_is_not_reported(monkeypatch):
    """When the weight loader of every mapping declines the tensor, it is not
    reported as loaded under the name of an earlier mapping."""
    loaded, calls = _load(
        monkeypatch,
        success=False,
        weights=[(EXPERT_W1, torch.ones(2, 2))],
    )
    assert loaded == set()
    assert calls == [(PARAM_NAME, "w1", 0)]


@pytest.mark.parametrize("weights", [[]])
def test_no_weights_loads_nothing(monkeypatch, weights):
    loaded, calls = _load(monkeypatch, success=True, weights=weights)
    assert loaded == set()
    assert calls == []
