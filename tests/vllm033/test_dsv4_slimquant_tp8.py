"""V4 TP8 has replicated input tokens and eight disjoint expert shards."""
from types import SimpleNamespace

import pytest

from hcu_vllm_das.moe.dsv4_slimquant import _local_tp8


@pytest.mark.parametrize("override", [
    {}, {"use_ep": False}, {"ep_size": 4}, {"pcp_size": 2},
    {"dp_size": 8}, {"all2all_backend": "deepep_auto"},
    {"use_all2all_kernels": True}, {"tp_size": 8},
])
def test_local_tp8_scope(override):
    target = SimpleNamespace(tensor_parallel_size=8, data_parallel_size=1)
    parallel = SimpleNamespace(**({
        "use_ep": True, "ep_size": 8, "dp_size": 1, "tp_size": 1,
        "pcp_size": 1, "all2all_backend": "allgather_reducescatter",
        "use_all2all_kernels": False,
    } | override))
    assert _local_tp8(parallel, target) == (not override)
    target.tensor_parallel_size = 1
    target.data_parallel_size = 8
    assert not _local_tp8(parallel, target)
