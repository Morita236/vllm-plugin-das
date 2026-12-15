# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests for PR-1: Qwen4 INT8 ASM MoE EP2/DP2, 3D Linear flatten, and pure-HIP kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import int8_activation
from hcu_vllm_das.moe import fused_moe_aiter, int8_asm, int8_experts
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    int8_w8a8_moe_quant_config,
)


def _ep2_dp2_config(
    *, dp_size: int = 2, all2all_backend: str = "allgather_reducescatter", elastic_max: int = 2
):
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=2,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend=all2all_backend,
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=512,
        num_local_experts=128,
        num_logical_experts=256,
        activation=MoEActivation.SILU,
        device="cuda",
        in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.Default,
        moe_backend="aiter",
        moe_parallel_config=parallel,
        elastic_ep_max_dp_size=elastic_max,
    )


def test_ep2_dp2_and_deepep_ht_admission(monkeypatch):
    monkeypatch.setattr(int8_experts, "_device_architecture", lambda device=None: "gfx936")
    for backend in ("allgather_reducescatter", "deepep_high_throughput"):
        cfg = _ep2_dp2_config(dp_size=2, all2all_backend=backend, elastic_max=2)
        assert int8_experts.config_rejection(cfg) is None
        assert int8_experts.HcuAiterInt8Experts._supports_parallel_config(
            cfg.moe_parallel_config
        )

    # DP=4 on EP=2 remains rejected.
    bad_dp = _ep2_dp2_config(dp_size=4, elastic_max=1)
    assert int8_experts.config_rejection(bad_dp) is not None

    # elastic_ep_max_dp_size > dp_size remains rejected.
    bad_elastic = _ep2_dp2_config(dp_size=1, elastic_max=2)
    assert int8_experts.config_rejection(bad_elastic) is not None


def test_empty_batch_m0_early_return_across_int8_stack(monkeypatch):
    monkeypatch.setattr(int8_experts, "_require_active", lambda: "gfx936")
    monkeypatch.setattr(int8_experts, "_device_architecture", lambda device=None: "gfx936")

    cfg = _ep2_dp2_config(dp_size=2, all2all_backend="deepep_high_throughput", elastic_max=2)
    quant = int8_w8a8_moe_quant_config(
        w1_scale=torch.ones((128, 1024, 1)),
        w2_scale=torch.ones((128, 2048, 1)),
        a1_scale=None,
        a2_scale=None,
        per_act_token_quant=True,
    )
    expert = int8_experts.HcuAiterInt8Experts(cfg, quant)

    # Empty batch (m=0) with DeepEP HT ExpertTokensMetadata returns cleanly without launching kernels.
    out = torch.empty((0, 2048), dtype=torch.bfloat16)
    x = torch.empty((0, 2048), dtype=torch.bfloat16)
    w1 = torch.empty((128, 1024, 2048), dtype=torch.int8)
    w2 = torch.empty((128, 2048, 512), dtype=torch.int8)
    ids = torch.empty((0, 8), dtype=torch.int32)
    weights = torch.empty((0, 8), dtype=torch.float32)
    emap = torch.arange(256, dtype=torch.int32)
    emap[128:] = -1
    meta = mk.ExpertTokensMetadata(
        expert_num_tokens=torch.zeros(128, dtype=torch.int32),
        expert_num_tokens_cpu=None,
    )
    monkeypatch.setattr(
        fused_moe_aiter,
        "_load_aiter_api",
        lambda: pytest.fail("m=0 should return early before AITER lookup"),
    )
    expert.apply(
        output=out,
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=weights,
        topk_ids=ids,
        activation=MoEActivation.SILU,
        global_num_experts=256,
        expert_map=emap,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=meta,
        apply_router_weight_on_input=False,
    )

    # AllGather-RS backend must still reject non-None expert_tokens_meta.
    cfg_agrs = _ep2_dp2_config(dp_size=2, all2all_backend="allgather_reducescatter", elastic_max=2)
    expert_agrs = int8_experts.HcuAiterInt8Experts(cfg_agrs, quant)
    with pytest.raises(ValueError, match="unsupported routing/quantization contract"):
        expert_agrs.apply(
            output=out,
            hidden_states=x,
            w1=w1,
            w2=w2,
            topk_weights=weights,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            global_num_experts=256,
            expert_map=emap,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(0),
            workspace2=torch.empty(0),
            expert_tokens_meta=meta,
            apply_router_weight_on_input=False,
        )

    # Direct fused_moe_aiter & int8_asm m=0 early returns.
    res = fused_moe_aiter.apply_aiter_int8_moe(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=weights,
        topk_ids=ids,
        moe_config=cfg,
        quant_config=quant,
        activation=MoEActivation.SILU,
        expert_map=emap,
        output_dtype=torch.bfloat16,
        output=out,
    )
    assert res is out
    asm_res = int8_asm.execute(
        native=SimpleNamespace(),
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_ids=ids,
        topk_weights=weights,
        w1_scale=quant.w1_scale,
        w2_scale=quant.w2_scale,
        expert_map=emap,
        global_num_experts=256,
        activation="silu",
        output_dtype=torch.bfloat16,
        moe_config=SimpleNamespace(config={"SOL_ID1": 10010, "SOL_ID2": 20000, "BLOCK_SIZE_M": 16}),
        output=out,
    )
    assert asm_res is out


def test_column_parallel_linear_3d_flatten_patch():
    from vllm.model_executor.layers import linear as linear_mod

    int8_activation._patch_column_parallel_linear_3d()
    # Idempotent
    fn_first = linear_mod.ColumnParallelLinear.forward
    int8_activation._patch_column_parallel_linear_3d()
    assert linear_mod.ColumnParallelLinear.forward is fn_first
    assert getattr(fn_first, "_hcu_3d_flattened", False)

    seen_shapes = []

    class _FakeQuant:
        def apply(self, layer, x, bias=None):
            seen_shapes.append(tuple(x.shape))
            return x[..., :4] * 2.0

    layer = object.__new__(linear_mod.ColumnParallelLinear)
    layer.bias = None
    layer.skip_bias_add = True
    layer.gather_output = False
    layer.tp_size = 1
    layer.return_bias = True
    layer.quant_method = _FakeQuant()

    x3d = torch.ones((2, 3, 8), dtype=torch.bfloat16)
    out, out_bias = layer.forward(x3d)
    assert seen_shapes == [(6, 8)]
    assert tuple(out.shape) == (2, 3, 4)
    assert out_bias is None


def test_tuned_sol_id1_and_arbitrary_m_global_profile(monkeypatch):
    # Tuned gfx936 SOL_ID1 for EP2 E=128 Qwen4.
    monkeypatch.delenv("VLLM_HCU_MOE_TUNED_SOL1", raising=False)
    assert int8_asm._select_tuned_sol_id1(10010, 20000, 16, 12, (128, 1024, 2048), (128, 2048, 512)) == 10006
    assert int8_asm._select_tuned_sol_id1(10010, 20000, 16, 64, (128, 1024, 2048), (128, 2048, 512)) == 10007
    assert int8_asm._select_tuned_sol_id1(10010, 20000, 16, 4, (128, 1024, 2048), (128, 2048, 512)) == 10010
    monkeypatch.setenv("VLLM_HCU_MOE_TUNED_SOL1", "0")
    assert int8_asm._select_tuned_sol_id1(10010, 20000, 16, 64, (128, 1024, 2048), (128, 2048, 512)) == 10010

    # Arbitrary M (e.g. M=7) borrows global profile when plan has positive ints.
    profile = SimpleNamespace(
        solution_type="asm",
        need_shuffle=False,
        need_shuffle_scale=False,
        config={"SOL_ID1": 10010, "SOL_ID2": 20000, "BLOCK_SIZE_M": 16},
    )
    called = []
    api = SimpleNamespace(
        quant_type_w8a8="int8_w8a8",
        get_config=lambda *a, **kw: (False, SimpleNamespace(solution_type=None, config=None))
        if a[1] == 128
        else (True, profile),
        aiter_moe=lambda **kw: called.append(kw["moe_config"]) or "native",
    )
    monkeypatch.setattr(fused_moe_aiter, "_load_aiter_api", lambda: api)
    cfg = _ep2_dp2_config(dp_size=2)
    quant = int8_w8a8_moe_quant_config(
        w1_scale=torch.empty((128, 1024, 1)),
        w2_scale=torch.empty((128, 2048, 1)),
        a1_scale=None,
        a2_scale=None,
        per_act_token_quant=True,
    )
    emap = torch.arange(256, dtype=torch.int32)
    emap[128:] = -1
    assert (
        fused_moe_aiter.apply_aiter_int8_moe(
            hidden_states=torch.empty((7, 2048), dtype=torch.bfloat16),
            w1=torch.empty((128, 1024, 2048), dtype=torch.int8),
            w2=torch.empty((128, 2048, 512), dtype=torch.int8),
            topk_weights=torch.empty((7, 8), dtype=torch.float32),
            topk_ids=torch.zeros((7, 8), dtype=torch.int32),
            moe_config=cfg,
            quant_config=quant,
            activation="silu",
            expert_map=emap,
            output_dtype=torch.bfloat16,
            asm_only=True,
            allow_ep_global_profile=True,
        )
        == "native"
    )
    assert called == [profile]


def test_gfx936_guard_prevents_gfx936_hip_launch_on_gfx938_or_cpu(monkeypatch):
    assert int8_asm._is_gfx936_cuda_device(torch.device("cpu")) is False

    fake_cuda = SimpleNamespace(type="cuda")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(gcnArchName="gfx938:sramecc+:xnack-"),
    )
    assert int8_asm._is_gfx936_cuda_device(fake_cuda) is False

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(gcnArchName="gfx936:sramecc+:xnack-"),
    )
    assert int8_asm._is_gfx936_cuda_device(fake_cuda) is True
