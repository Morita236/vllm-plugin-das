# SPDX-License-Identifier: Apache-2.0
"""CPU checks for causal-convolution source specialization and shadow audit."""

import functools
import inspect
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _launcher(x, weight, conv_states, cache_indices, launch):
    return launch(conv_states, BLOCK_N=256)


@pytest.fixture
def invoke(monkeypatch):
    # Load the helper without registering the plugin's Triton operators.
    path = Path(__file__).resolve().parents[2] / "vllm_hcu/ops/gdn_causal_conv_tuning.py"
    monkeypatch.setitem(sys.modules, "vllm.logger", SimpleNamespace(init_logger=Mock()))
    run = runpy.run_path(str(path))["run"]
    monkeypatch.setitem(run.__globals__, "_gfx936", lambda _: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("VLLM_HCU_GDN_CONV_TILE_AUDIT", "1")

    class CpuInput(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    @torch.no_grad()
    def call(original, launch, tokens=8192):
        x = torch.empty(8192, 1, dtype=torch.bfloat16).expand(8192, tokens)
        weight = torch.empty(8192, 4, dtype=x.dtype)
        states = torch.tensor([[float("nan")], [0.0]], dtype=x.dtype)
        bound = inspect.signature(original).bind(
            x.as_subclass(CpuInput), weight, states, torch.tensor([1, 0]), launch
        )
        return run(original, bound)

    return call


def test_decorated_launcher_keeps_wrapper_and_runs_once(invoke):
    observed = Mock()

    @functools.wraps(_launcher)
    def wrapped(*args, **kwargs):
        observed()
        return _launcher(*args, **kwargs)

    launch = Mock()
    assert invoke(wrapped, launch) is launch.return_value
    observed.assert_called_once_with()
    launch.assert_called_once()


def test_closure_preserves_local_binding(invoke):
    local_tile = 256

    def original(x, weight, conv_states, cache_indices, launch):
        return launch(conv_states, BLOCK_N=local_tile)

    launch = Mock()
    assert invoke(original, launch) is launch.return_value
    launch.assert_called_once()


def test_changed_launch_contract_still_fails(invoke):
    def changed(x, weight, conv_states, cache_indices, launch):
        return launch(conv_states, BLOCK_N=512)

    with pytest.raises(RuntimeError, match="launch site changed"):
        invoke(changed, Mock())


@pytest.mark.parametrize("error", [OSError, TypeError])
def test_missing_source_uses_original_once(invoke, monkeypatch, error):
    monkeypatch.setattr(inspect, "getsource", Mock(side_effect=error))
    launch = Mock()
    assert invoke(_launcher, launch) is launch.return_value
    launch.assert_called_once()


@pytest.mark.parametrize("tokens,tile", [(8192, 1024), (16384, 2048)])
@pytest.mark.parametrize("changed", [None, "output", "state"])
def test_audit_compares_bf16_bits(invoke, tokens, tile, changed):
    calls = []

    def launch(states, **options):
        calls.append(options)
        output = torch.zeros(2, 3, dtype=states.dtype).T
        if len(calls) == 2:
            if changed == "output":
                output[0, 0] = -0.0
            if changed == "state":
                states[1, 0] = -0.0
        return output

    if changed:
        with pytest.raises(RuntimeError, match="cached state differs"):
            invoke(_launcher, launch, tokens)
    else:
        # The untouched NULL slot holds an unchanged NaN payload.
        invoke(_launcher, launch, tokens)
    assert calls == [{"BLOCK_N": 256}, {"BLOCK_N": tile, "num_warps": 8}]
