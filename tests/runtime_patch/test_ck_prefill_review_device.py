"""Opt-in, model-free gfx936 CK/native output and final-state qualification.

The operator owns the physical-card lock. This test never selects another card
and reports no throughput; CPU policy tests cover unavailable optional packages.
"""
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('VLLM_HCU_RUN_REVIEW_DEVICE_TESTS') != '1',
    reason='explicit physical-card owner authorization required')


def _install_rule(monkeypatch, snapshot, group_tokens=None, audit=False):
    import inspect

    import torch
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as core

    from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck
    from vllm_hcu.patch.worker.op_opt import _gdn_backend as backend

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert props.gcnArchName.split(':')[0] == 'gfx936'
    native = inspect.unwrap(core.ChunkGatedDeltaRule.forward_native)
    assert native.__code__.co_filename.endswith('qwen_gdn_linear_attn.py')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_PREFILL', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', str(int(snapshot)))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUPED', str(int(group_tokens is not None)))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUP_TOKENS', str(group_tokens or 65536))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_AUDIT', str(int(audit)))
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    # Snapshots are attached below. Leave the process-wide builder untouched.
    monkeypatch.setattr(ck, '_install_cpu_metadata', lambda *args: None)
    calls = []
    resolve = ck._load_ck_kernels

    def load():
        assert not torch.cuda.is_current_stream_capturing(), 'CK lookup during capture'
        kernels = resolve()
        assert kernels is not None, 'positive CK path must be installed'
        prefill, workspace = kernels

        def traced_prefill(q, *args, **kwargs):
            calls.append(('ck', q.shape[0]))
            return prefill(q, *args, **kwargs)

        return traced_prefill, workspace

    monkeypatch.setattr(ck, '_load_ck_kernels', load)

    class Rule:
        def forward_native(self, q, k, v, g, beta, initial_state, output_final_state,
                           cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                           use_qk_l2norm_in_kernel=True, core_attn_out=None):
            calls.append('original')
            return native(None, q, k, v, g, beta, initial_state, output_final_state,
                          cu_seqlens, chunk_indices, chunk_offsets,
                          use_qk_l2norm_in_kernel, core_attn_out)

    assert ck.install(SimpleNamespace(ChunkGatedDeltaRule=Rule))
    return Rule(), native, calls


def _inputs(lengths, snapshot, with_state=True):
    import torch
    import torch.nn.functional as F

    from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck

    torch.manual_seed(67920261218)
    total = sum(lengths)
    q, k = [F.normalize(torch.randn(1, total, 16, 128, device='cuda'), dim=-1)
            .to(torch.bfloat16).contiguous() for _ in range(2)]
    v = torch.randn(1, total, 32, 128, device='cuda', dtype=torch.bfloat16)
    g = -torch.rand(1, total, 32, device='cuda', dtype=torch.float32) * .2
    beta = torch.sigmoid(torch.randn_like(g))
    state = (torch.randn(len(lengths), 32, 128, 128, device='cuda') * .02
             if with_state else None)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    cu = torch.tensor(bounds, dtype=torch.int32, device='cuda')
    if snapshot:
        setattr(cu, ck._HOST_BOUNDS, tuple(bounds))
    return q, k, v, g, beta, state, True, cu


def _check_eager(monkeypatch, rule, native, inputs, *, audit=False, padded=False):
    import torch

    q, _, _, _, _, state, _, _ = inputs
    before = state.clone() if state is not None else None
    with torch.inference_mode():
        expected = native(None, *inputs, use_qk_l2norm_in_kernel=False)
        if audit:
            def reject_reset(*args, **kwargs):
                pytest.fail('grouped audit must preserve worker peak statistics')

            monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', reject_reset)
            peak_before = torch.cuda.max_memory_allocated(q.device)
        actual = rule.forward_native(*inputs, use_qk_l2norm_in_kernel=False)
        torch.cuda.synchronize()
        if audit:
            assert torch.cuda.max_memory_allocated(q.device) >= peak_before
    if before is not None:
        assert torch.equal(state, before), 'input cached state must stay unchanged'
    for field, result, reference in zip(('output', 'state'), actual, expected):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        assert torch.isfinite(result).all() and torch.isfinite(reference).all()
        delta = (result.float() - reference.float()).abs()
        rms = (delta.square().mean() / reference.float().square().mean().clamp_min(1e-12)).sqrt()
        assert rms <= .02, (field, float(rms))
        if padded:
            assert torch.equal(result, reference), 'padding must retain exact original results'
        elif field == 'output':
            torch.testing.assert_close(result, reference, atol=.002, rtol=.03)
        else:
            assert delta.max() <= .002 + .03 * reference.abs().max()
    if padded:
        assert torch.equal(actual[1][-1], before[-1]), 'padded cached state changed'


@pytest.mark.parametrize('lengths,snapshot,group_tokens,audit,with_state,launches', [
    ((8192,), False, None, False, True, [8192]),
    ((32769,), True, None, False, True, [32768, 1]),
    ((8192, 32769), True, 65536, False, True, [40961]),
    ((4096, 4096), True, 65536, True, True, [8192]),
    ((8192, 0), True, None, False, True, []),
    # The second group mixes a one-token continuation with a fresh sequence.
    ((32769, 8192), True, 32768, False, True, [32768, 8193]),
    ((32769, 8192), True, 32768, False, False, [32768, 8193]),
])
def test_real_ck_prefill_and_padded_fallback(
    monkeypatch, lengths, snapshot, group_tokens, audit, with_state, launches
):
    rule, native, calls = _install_rule(monkeypatch, snapshot, group_tokens, audit)
    inputs = _inputs(lengths, snapshot, with_state)
    padded = lengths[-1] == 0
    _check_eager(monkeypatch, rule, native, inputs, audit=audit, padded=padded)
    expected = ['original'] if audit or padded else []
    assert calls == expected + [('ck', tokens) for tokens in launches]


@pytest.mark.parametrize('snapshot', [False, True])
def test_capture_replays_live_boundaries(monkeypatch, snapshot):
    """Replay native GDN on different splits, then check eager CK on the same cu."""
    import torch
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    rule, native, calls = _install_rule(monkeypatch, snapshot)
    inputs = _inputs((4096, 4096), snapshot)
    cu = inputs[-1]
    builder = SimpleNamespace(gdn_prefill_backend='triton')

    def metadata(split):
        cpu = torch.tensor([0, split, 8192], dtype=cu.dtype)
        return GDNAttentionMetadataBuilder._build_chunk_metadata(
            builder, cpu.to(cu.device), cpu, cu.device)

    indices, offsets = metadata(4096)
    with torch.inference_mode():
        # Warm up the real FLA kernels before capture.
        native(None, *inputs, indices, offsets, use_qk_l2norm_in_kernel=False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = rule.forward_native(*inputs, indices, offsets, use_qk_l2norm_in_kernel=False)
        assert calls == ['original']
        # Total token count, number of chunks and buffer addresses stay fixed.
        for split in (4096, 2048, 6144):
            cu[1].fill_(split)
            new_indices, new_offsets = metadata(split)
            indices.copy_(new_indices)
            offsets.copy_(new_offsets)
            graph.replay()
            expected = native(None, *inputs, new_indices, new_offsets,
                              use_qk_l2norm_in_kernel=False)
            for actual, reference in zip(result, expected):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)

    # No builder refresh for the captured cu. A stale CPU snapshot would
    # split the two sequences at 4096 despite the last device-side update.
    _check_eager(monkeypatch, rule, native, inputs)
    assert calls == ['original', ('ck', 6144), ('ck', 2048)]
