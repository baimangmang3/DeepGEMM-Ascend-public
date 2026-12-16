"""Collective registration for the device-selected EP64 Combine schedule."""
from typing import NamedTuple


AUTO_WORKSPACE = 6  # layout::PodUnionSync::kAuto


def has_urma_octets(group, comm_name):
    """Validate HCCL layer-zero rank membership once, before choosing a common layout."""
    import torch
    import torch.distributed as dist
    from .. import _C

    local = _C._mega_moe_has_local_urma_octet(comm_name, group.rank())
    vote = torch.tensor(int(local), device='npu', dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    return bool(vote.item())


class PodUnionFlashPolicy(NamedTuple):
    combine_urma: bool
    union_sync: None = None

    @property
    def backend(self) -> str:
        return 'auto' if self.combine_urma else 'mte'


def select_pod_union_flash_policy(num_tokens: int, *, ep: int, local_ranks: int,
                                  hidden: int, intermediate_hidden: int, experts: int,
                                  topk: int, shared: int, low_latency: bool | None,
                                  force_mte: bool = False) -> PodUnionFlashPolicy:
    """Compatibility for older launchers. Only the device can select V0 or V5 for a call."""
    eligible = (ep, local_ranks, hidden, intermediate_hidden, experts, topk, shared) == (64, 8, 5120, 2304, 384, 6, 1)
    return PodUnionFlashPolicy(eligible and not force_mte and low_latency is not False)
