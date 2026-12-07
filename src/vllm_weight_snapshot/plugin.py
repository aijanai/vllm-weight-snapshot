# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM general plugin: wraps Worker.load_model when VLLM_WEIGHT_SNAPSHOT_DIR is set.

vLLM loads general plugins in every process, so the patch reaches the workers.
It steps aside when vLLM already ships the snapshot (the upstream PRs)."""

import functools
import logging
import os

logger = logging.getLogger("vllm.weight_snapshot.plugin")
_patched = False


def register() -> None:
    global _patched
    if _patched:
        return
    _patched = True
    _patch_fused_finalize()
    gdn = os.getenv("VLLM_WEIGHT_SNAPSHOT_GDN_CACHE")
    if gdn != "0" and (gdn == "1" or os.getenv("VLLM_WEIGHT_SNAPSHOT_DIR")):
        from vllm_weight_snapshot import gdn_cache

        gdn_cache.install()
    if not os.getenv("VLLM_WEIGHT_SNAPSHOT_DIR"):
        return
    try:
        import vllm.device_allocator.weight_snapshot  # noqa: F401
    except ImportError:
        pass
    else:
        logger.info("vLLM ships the weight snapshot; the plugin stays inactive")
        return
    from vllm.v1.worker import gpu_worker

    gpu_worker.Worker.load_model = _wrap(gpu_worker.Worker.load_model)


def _wrap(original):
    @functools.wraps(original)
    def load_model(self, *args, load_dummy_weights: bool = False, **kwargs):
        if load_dummy_weights:
            return original(self, *args, load_dummy_weights=True, **kwargs)
        from vllm_weight_snapshot import _env as envs
        from vllm_weight_snapshot import core

        path = core.resolve(
            envs.VLLM_WEIGHT_SNAPSHOT_DIR,
            core.weights_key(self.vllm_config),
            self.rank,
            clear=envs.VLLM_WEIGHT_SNAPSHOT_CLEAR,
            rebuild=envs.VLLM_WEIGHT_SNAPSHOT_REBUILD,
        )
        if path is None:
            return original(self, *args, **kwargs)
        runner = self.model_runner
        load = runner.load_model
        # The worker keeps its own memory pool and config contexts; only the
        # runner's load goes through the snapshot.
        runner.load_model = lambda load_dummy_weights=False: core.load_model(
            runner, path, load
        )
        try:
            return original(self, *args, **kwargs)
        finally:
            del runner.load_model

    return load_model


def _fused_finalize_setting() -> bool | None:
    value = os.getenv("VLLM_FLASHINFER_MOE_FUSED_FINALIZE")
    return None if value is None else bool(int(value))


def _patch_fused_finalize() -> None:
    """VLLM_FLASHINFER_MOE_FUSED_FINALIZE=0 asks FlashInfer's CUTLASS MoE for the
    deterministic finalize; 1 allows the fused (atomic) one; unset keeps
    FlashInfer's default. Same variable as vllm-project/vllm#66905."""
    setting = _fused_finalize_setting()
    if setting is None:
        return
    try:
        from vllm.model_executor.layers.fused_moe.experts import (
            flashinfer_cutlass_moe as mod,
        )
    except ImportError:
        logger.warning("FlashInfer CUTLASS MoE not found; fused finalize unchanged")
        return
    fn = mod.flashinfer_cutlass_fused_moe
    if getattr(fn, "_weight_snapshot_fused_finalize", None) is not None:
        return

    @functools.wraps(fn)
    def call(*args, **kwargs):
        kwargs.setdefault("use_fused_finalize", setting)
        return fn(*args, **kwargs)

    call._weight_snapshot_fused_finalize = setting
    mod.flashinfer_cutlass_fused_moe = call
    logger.info("FlashInfer MoE fused finalize forced to %s", setting)
