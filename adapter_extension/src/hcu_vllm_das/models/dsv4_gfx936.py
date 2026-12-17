# SPDX-License-Identifier: Apache-2.0
"""Keep the requested Torch mHC route off gfx938-only TileLang kernels."""

import os


def _head(hidden_states, hc_fn, hc_scale, hc_base, rms_norm_eps, hc_eps):
    import torch

    # Same fallback and layout as Core's HCHeadOp when TileLang is unavailable.
    branches, width = hidden_states.shape[-2:]
    x = hidden_states.view(-1, branches, width)
    out = torch.empty((x.shape[0], width), device=x.device, dtype=torch.bfloat16)
    torch.ops.vllm.hc_head_triton(
        x, hc_fn, hc_scale, hc_base, out, width, rms_norm_eps, hc_eps, branches
    )
    return out.view(*hidden_states.shape[:-2], width)


def use_gfx936_reference_ops(model):
    if os.environ.get("HCU_VLLM_MHC_IMPL") != "torch":
        return
    import torch
    from vllm.model_executor.layers.mhc import HCHeadOp, MHCPostOp

    if not torch.version.hip or not torch.cuda.is_available():
        return
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx936":
        return
    # The Adapter handles pre and fused post/pre, but standalone post and
    # head still dispatch to Core TileLang. Scope the override to this model.
    for op in model.modules():
        if type(op) is MHCPostOp:
            op._forward_method = op.forward_native
        elif type(op) is HCHeadOp:
            op._forward_method = _head
