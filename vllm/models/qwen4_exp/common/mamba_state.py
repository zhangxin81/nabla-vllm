# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from vllm.config import VllmConfig

_NIXL_CONNECTORS = frozenset(
    {"NixlConnector", "NixlPullConnector", "NixlPushConnector"}
)
_SPECULATIVE_WINDOW_KEY = "mamba_speculative_window"


def _nixl_extra_configs(
    connector: str | None, extra_config: dict[str, Any]
) -> list[dict[str, Any]]:
    if connector in _NIXL_CONNECTORS:
        return [extra_config]
    if connector != "MultiConnector":
        return []

    configs: list[dict[str, Any]] = []
    for child in extra_config.get("connectors", []):
        configs.extend(
            _nixl_extra_configs(
                child.get("kv_connector"),
                child.get("kv_connector_extra_config") or {},
            )
        )
    return configs


def resolve_mamba_speculative_window(
    vllm_config: VllmConfig, local_num_spec: int
) -> int:
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if transfer_config is None:
        return local_num_spec

    extra_config = getattr(transfer_config, "kv_connector_extra_config", None) or {}
    configs = _nixl_extra_configs(
        getattr(transfer_config, "kv_connector", None), extra_config
    )
    if not configs or not any(
        config.get(_SPECULATIVE_WINDOW_KEY) is not None for config in configs
    ):
        return local_num_spec

    windows: set[int] = set()
    for config in configs:
        value = config.get(_SPECULATIVE_WINDOW_KEY)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"{_SPECULATIVE_WINDOW_KEY} must be set to a positive integer "
                f"on every NIXL connector, got {value!r}."
            )
        if value <= 0 or value < local_num_spec:
            raise ValueError(
                f"{_SPECULATIVE_WINDOW_KEY} must be positive and at least "
                f"num_speculative_tokens: window={value}, "
                f"num_speculative_tokens={local_num_spec}."
            )
        windows.add(value)

    if len(windows) != 1:
        raise ValueError(
            f"NIXL connectors must agree on {_SPECULATIVE_WINDOW_KEY}, "
            f"got {sorted(windows)}."
        )
    return windows.pop()
