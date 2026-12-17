from types import SimpleNamespace

import torch
from compressed_tensors.quantization import QuantizationArgs
from hcu_vllm_das.models.dsv4_dispatch import _ct_channel_int8, _flatten_tokens


def test_ct_channel_int8_scope():
    weights = QuantizationArgs(num_bits=8, type="int", strategy="channel")
    inputs = QuantizationArgs(num_bits=8, type="int", strategy="token", dynamic=True)
    config = SimpleNamespace(
        get_name=lambda: "compressed-tensors",
        target_scheme_map={"Linear": {"weights": weights, "input_activations": inputs}},
    )
    assert _ct_channel_int8(config)
    weights.num_bits = 4
    assert not _ct_channel_int8(config)
    assert not _ct_channel_int8(None)


def test_batched_int8_projection_preserves_tokens():
    def kernel(weight, x, bias):
        assert x.ndim == 2
        return x @ weight + bias

    w, b = torch.randn(8, 3), torch.randn(3)
    for x in (torch.randn(5, 8), torch.randn(2, 4, 8).transpose(0, 1),
              torch.randn(0, 4, 8), torch.randn(2, 1, 4, 8)):
        torch.testing.assert_close(_flatten_tokens(kernel)(w, x, b), x @ w + b)
