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
