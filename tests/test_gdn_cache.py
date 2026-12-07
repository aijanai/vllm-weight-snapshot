import sys
import types

import pytest

from vllm_weight_snapshot import gdn_cache


def test_install_skips_flashinfer_with_disk_cache(monkeypatch):
    mod = types.ModuleType(gdn_cache.TARGET)
    mod._disk_kernel_name = lambda *a: None
    mod.cached_compile = original = object()
    monkeypatch.setitem(sys.modules, gdn_cache.TARGET, mod)
    gdn_cache.install()
    assert mod.cached_compile is original


def test_install_defers_until_import(monkeypatch):
    monkeypatch.delitem(sys.modules, gdn_cache.TARGET, raising=False)
    before = list(sys.meta_path)
    gdn_cache.install()
    gdn_cache.install()
    added = [f for f in sys.meta_path if f not in before]
    for f in added:
        sys.meta_path.remove(f)
    assert len(added) == 1


def test_patch_on_real_flashinfer():
    pytest.importorskip("cutlass")
    fi = pytest.importorskip(gdn_cache.TARGET)
    if hasattr(fi, "_disk_kernel_name"):
        pytest.skip("FlashInfer already caches GDN kernels on disk")
    assert gdn_cache.patch(fi)
    assert not gdn_cache.patch(fi)
