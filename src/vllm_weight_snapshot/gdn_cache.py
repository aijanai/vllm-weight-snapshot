# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk cache for FlashInfer's CuTe-DSL GDN prefill kernels on FlashInfer < 0.7.5.

Backport of flashinfer-ai/flashinfer#9357: those versions keep the compiled
kernels in memory only, so every start recompiles them (about 10 s on GB10).
The patch is applied when FlashInfer imports the module, never earlier, so the
plugin does not import CUDA libraries in processes that would not."""

import glob
import hashlib
import importlib.abc
import importlib.util
import logging
import os
import sys

logger = logging.getLogger("vllm.weight_snapshot.gdn_cache")
TARGET = "flashinfer.gdn_kernels.delta_rule_dsl.custom_compile_cache"
_MODULE = "gdn_delta_rule_dsl"


def install() -> None:
    mod = sys.modules.get(TARGET)
    if mod is not None:
        patch(mod)
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


def patch(mod) -> bool:
    if hasattr(mod, "_disk_kernel_name") or getattr(mod, "_weight_snapshot_gdn", False):
        return False  # FlashInfer already has the disk cache
    try:
        from cutlass import cute
        from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel
    except ImportError:
        return False
    original = mod.cached_compile
    here = os.path.dirname(os.path.abspath(mod.__file__))

    def disk_module(func):
        dirs = {here}
        for cls in type(func).__mro__:
            src = getattr(sys.modules.get(cls.__module__), "__file__", None)
            if src and cls.__module__.startswith("flashinfer."):
                dirs.add(os.path.dirname(os.path.abspath(src)))
        dirs = sorted(dirs)
        extra = [os.path.basename(d) for d in dirs if d != here]
        files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "*.py")))
        return "_".join([_MODULE, *extra]), tuple(files)

    def cached_compile(func, *args, compile_options=None, **kwargs):
        key = (func._get_compile_key(), mod._compile_options_key(compile_options))
        compiled = mod._in_mem_compile_cache.get(key)
        if compiled is not None:
            return compiled
        key_repr = repr(key)
        if " at 0x" in key_repr or not mod._has_option_value(
            compile_options, cute.EnableTVMFFI, True
        ):
            return original(func, *args, compile_options=compile_options, **kwargs)
        name = f"{type(func).__name__}_{hashlib.sha256(key_repr.encode()).hexdigest()[:24]}"
        module, files = disk_module(func)

        def compile_fn():
            # The original stores in memory too; the entry is overwritten below.
            return original(func, *args, compile_options=compile_options, **kwargs)

        compiled = build_and_load_cute_dsl_kernel(module, name, compile_fn, files)
        mod._in_mem_compile_cache[key] = compiled
        return compiled

    mod.cached_compile = cached_compile
    mod._weight_snapshot_gdn = True
    logger.info("FlashInfer GDN prefill kernels cached on disk (backport of #9357)")
    return True
