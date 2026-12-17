import torch

from hcu_vllm_das.qwen4.model import _mtp_int8_apply


def test_mtp_hidden_projection():
    def gemm(w, x, bias):
        assert x.ndim == 2
        return x @ w + bias

    apply = _mtp_int8_apply(gemm)
    weight, bias = torch.randn(8, 6), torch.randn(6)
    for tokens in (0, 1, 17):
        x = torch.randn(4, tokens, 8).transpose(0, 1)
        torch.testing.assert_close(apply(weight, x, bias), x @ weight + bias)
        rows = x.flatten(0, 1)
        torch.testing.assert_close(apply(weight, rows, bias), rows @ weight + bias)
