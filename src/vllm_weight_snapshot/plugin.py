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
    if _patched or not os.getenv("VLLM_WEIGHT_SNAPSHOT_DIR"):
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
    _patched = True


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
