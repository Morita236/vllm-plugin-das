"""Keep the official main/draft models with load-scoped channel-scale aliases."""

from vllm.models.deepseek_v4.amd import dspark as core_dspark
from vllm.models.deepseek_v4.amd import model as core_model
from vllm.models.deepseek_v4.amd import mtp as core_mtp

from ..dsv4_registration import is_channel_quantization
from ..quantization.dsv4_scale_loader import ChannelScaleParameters, load_channel_scales
from .dsv4_gfx936 import use_gfx936_reference_ops


def _ct_channel_int8(quant):
    """Core maps .scale to .weight_scale_inv even on channel-INT8 linears."""
    if quant is None or quant.get_name() != "compressed-tensors":
        return False
    scheme = getattr(quant, "target_scheme_map", {}).get("Linear") or {}
    weights = scheme.get("weights")
    inputs = scheme.get("input_activations")
    return (
        getattr(weights, "type", None) == "int"
        and weights.num_bits == 8 and weights.strategy == "channel"
        and getattr(inputs, "type", None) == "int"
        and inputs.num_bits == 8 and inputs.strategy == "token" and inputs.dynamic
    )


def _flatten_tokens(apply_weights):
    """Keep the Triton INT8 GEMM two-dimensional for batched projections."""
    def apply(layer, x, bias=None):
        if x.ndim <= 2:
            return apply_weights(layer, x, bias)
        y = apply_weights(layer, x.flatten(0, -2), bias)
        return y.reshape(*x.shape[:-1], y.shape[-1])

    return apply


def _adapt_ct_linears(model):
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonInt8ScaledMMLinearKernel,
    )

    for layer in model.modules():
        kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
        if isinstance(kernel, TritonInt8ScaledMMLinearKernel):
            kernel.apply_weights = _flatten_tokens(kernel.apply_weights)


class ChannelDeepseekV4Model(ChannelScaleParameters, core_model.DeepseekV4Model):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        quant = vllm_config.quant_config
        ct_int8 = _ct_channel_int8(quant)
        self._hcu_channel_scales = is_channel_quantization(quant) or ct_int8
        if ct_int8:
            _adapt_ct_linears(self)
            use_gfx936_reference_ops(self)

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_model.DeepseekV4Model.load_weights, weights)


class DeepseekV4ForCausalLM(core_model.DeepseekV4ForCausalLM):
    model_cls = ChannelDeepseekV4Model


class DeepSeekV4MTP(ChannelScaleParameters, core_mtp.DeepSeekV4MTP):
    """Native MTP loads its projections independently of the main model."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._ct_int8 = _ct_channel_int8(self.quant_config)
        if self._ct_int8:
            _adapt_ct_linears(self)
            use_gfx936_reference_ops(self)

    def load_weights(self, weights):
        if not self._ct_int8:
            return super().load_weights(weights)
        return load_channel_scales(self, core_mtp.DeepSeekV4MTP.load_weights, weights)


class DSparkDeepseekV4ForCausalLM(ChannelScaleParameters, core_dspark.DSparkDeepseekV4ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._hcu_channel_scales = is_channel_quantization(vllm_config.quant_config)

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_dspark.DSparkDeepseekV4ForCausalLM.load_weights, weights)
