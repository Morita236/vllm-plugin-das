# SPDX-License-Identifier: Apache-2.0
"""Check both BoltOPs HC package layouts without invoking device kernels."""

import sys
from types import ModuleType

import pytest

from hcu_vllm_das import qwen4_new_kernels as kernels


@pytest.fixture
def triton_pkg(monkeypatch):
    loader = kernels._load_boltops_hc_combine_norm
    loader.cache_clear()
    monkeypatch.delenv("VLLM_HCU_HC_COMBINE_BOLTOPS", raising=False)
    pkg = ModuleType("boltops.generic.triton")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setitem(sys.modules, pkg.__name__ + ".hc_combine", None)
    yield pkg
    loader.cache_clear()


def _module():
    mod = ModuleType("boltops.generic.triton.hc_combine")
    mod.hc_combine_norm = lambda *args: None
    mod._hc_combine_norm_row_split = lambda *args: None
    mod._split_supported = lambda n: n == 2048
    return mod


def test_legacy_module_keeps_priority(triton_pkg):
    original = triton_pkg.hc_combine_norm = _module()
    triton_pkg.hc_combine = _module()
    assert kernels._load_boltops_hc_combine_norm() is original


def test_function_reexport_uses_provider(triton_pkg):
    mod = triton_pkg.hc_combine = _module()
    triton_pkg.hc_combine_norm = mod.hc_combine_norm
    assert kernels._load_boltops_hc_combine_norm() is mod


@pytest.mark.parametrize("missing", ["_split_supported", "_hc_combine_norm_row_split"])
def test_incomplete_provider_falls_back(triton_pkg, missing):
    mod = triton_pkg.hc_combine = _module()
    triton_pkg.hc_combine_norm = mod.hc_combine_norm
    delattr(mod, missing)
    assert kernels._load_boltops_hc_combine_norm() is None


def test_unrelated_function_falls_back(triton_pkg):
    triton_pkg.hc_combine = _module()
    triton_pkg.hc_combine_norm = lambda *args: None
    assert kernels._load_boltops_hc_combine_norm() is None


def test_missing_provider_falls_back(triton_pkg):
    triton_pkg.hc_combine_norm = lambda *args: None
    assert kernels._load_boltops_hc_combine_norm() is None


def test_opt_out_is_preserved(triton_pkg, monkeypatch):
    mod = triton_pkg.hc_combine = _module()
    triton_pkg.hc_combine_norm = mod.hc_combine_norm
    monkeypatch.setenv("VLLM_HCU_HC_COMBINE_BOLTOPS", "0")
    assert kernels._load_boltops_hc_combine_norm() is None


def test_only_first_successful_row_split_is_logged(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    ns = SimpleNamespace()

    def register(name, **kwargs):
        def wrap(fn):
            ns.hc_combine_norm_v4 = fn
            fn.register_fake = lambda fake: fake
            return fn
        return wrap

    monkeypatch.setattr(kernels, "torch", SimpleNamespace(
        ops=SimpleNamespace(hcu_das_qwen4=ns),
        library=SimpleNamespace(custom_op=register),
    ))
    info = Mock()
    monkeypatch.setattr(kernels._hc_logger, "info", info)
    monkeypatch.setenv("VLLM_HCU_HC_COMBINE_BOLTOPS_MIN_ROWS", "320")
    mod = _module()
    mod._hc_combine_norm_row_split = Mock(return_value="fast")
    call = kernels._build_hc_combine_norm_dispatch(mod, lambda *args: "core")
    x = SimpleNamespace(shape=(256, 8192), is_contiguous=lambda: True)
    args = (x, None, None, None, 1e-6, 4)
    assert call(*args) == "core"
    x.shape = (10240, 8000)
    assert call(*args) == "core"
    info.assert_not_called()
    x.shape = (10240, 8192)
    assert call(*args) == "fast"
    assert call(*args) == "fast"
    assert mod._hc_combine_norm_row_split.call_count == 2
    info.assert_called_once()
    assert info.call_args.args[1:] == (10240, 2048, 4)
