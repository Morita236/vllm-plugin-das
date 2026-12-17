from types import SimpleNamespace

import pytest

from hcu_vllm_das.moe.int8_experts import _parallel_supported


@pytest.mark.parametrize("change", [
    {}, {"dp_size": 4}, {"use_ep": False}, {"ep_size": 8}, {"tp_size": 2},
    {"enable_eplb": True}, {"pcp_size": 2}, {"is_sequence_parallel": True},
    {"all2all_backend": "deepep_auto"}, {"use_passthrough_all2all": True},
])
def test_qwen4_int8_dp2_admission(change):
    parallel = SimpleNamespace(**({
        "use_passthrough_all2all": False, "enable_eplb": False,
        "pcp_size": 1, "is_sequence_parallel": False, "dp_size": 2,
        "use_ep": True, "ep_size": 2, "tp_size": 1,
        "all2all_backend": "allgather_reducescatter",
    } | change))
    assert _parallel_supported(parallel) == (not change)
