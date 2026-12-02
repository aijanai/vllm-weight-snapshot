# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Settings read from the environment on each access, with the same names as
the vLLM PRs, so moving to an upstream vLLM needs no configuration change."""

import os

_FLAGS = (
    "VLLM_WEIGHT_SNAPSHOT_AUDIT",
    "VLLM_WEIGHT_SNAPSHOT_CLEAR",
    "VLLM_WEIGHT_SNAPSHOT_REBUILD",
)


def __getattr__(name: str):
    if name in _FLAGS:
        return bool(int(os.getenv(name, "0")))
    if name == "VLLM_WEIGHT_SNAPSHOT_DIR":
        return os.getenv(name) or None
    if name == "VLLM_WEIGHT_SNAPSHOT_SKIP_FUNCS":
        return os.getenv(name, "")
    raise AttributeError(name)
