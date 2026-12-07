# SPDX-License-Identifier: Apache-2.0
"""The fused-finalize opt-out, against a stand-in for vLLM's MoE module."""

import sys
import types

import pytest

from vllm_weight_snapshot import plugin

MOD = "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe"


@pytest.fixture
def fake_moe(monkeypatch):
    calls = []
    parts = MOD.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    mod = sys.modules[MOD]
    monkeypatch.setattr(
        sys.modules[".".join(parts[:-1])], parts[-1], mod, raising=False
    )
    monkeypatch.setattr(
        mod,
        "flashinfer_cutlass_fused_moe",
        lambda *a, **k: calls.append(k),
        raising=False,
    )
    return mod, calls


@pytest.mark.parametrize(("value", "expected"), [("0", False), ("1", True)])
def test_fused_finalize_setting_is_passed(fake_moe, monkeypatch, value, expected):
    mod, calls = fake_moe
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_FUSED_FINALIZE", value)
    plugin._patch_fused_finalize()
    mod.flashinfer_cutlass_fused_moe(1, 2)
    mod.flashinfer_cutlass_fused_moe(1, 2, use_fused_finalize=not expected)
    assert calls == [
        {"use_fused_finalize": expected},
        {"use_fused_finalize": not expected},
    ]


def test_unset_keeps_flashinfer_default(fake_moe, monkeypatch):
    mod, calls = fake_moe
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_FUSED_FINALIZE", raising=False)
    plugin._patch_fused_finalize()
    mod.flashinfer_cutlass_fused_moe(1)
    assert calls == [{}]
