import os
from typing import Literal, NamedTuple


class PodUnionFlashPolicy(NamedTuple):
    combine_urma: bool
    union_sync: Literal['v5'] | None

    @property
    def backend(self) -> str:
        return (self.union_sync or 'v0') if self.combine_urma else 'mte'


def select_pod_union_flash_policy(num_tokens: int, *, ep: int, local_ranks: int,
                                  hidden: int, intermediate_hidden: int, experts: int,
                                  topk: int, shared: int, low_latency: bool | None,
                                  force_mte: bool = False) -> PodUnionFlashPolicy:
    if (force_mte or low_latency is False or
            (ep, local_ranks, hidden, intermediate_hidden, experts, topk, shared)
            != (64, 8, 5120, 2304, 384, 6, 1)):
        return PodUnionFlashPolicy(False, None)
    urma_min = int(os.environ.get('DEEP_GEMM_POD_UNION_URMA_MIN_TOKENS', '32'))
    if num_tokens == 512 or (num_tokens in (32, 64, 128, 256) and num_tokens >= urma_min):
        return PodUnionFlashPolicy(True, None)
    if num_tokens == 1024:
        return PodUnionFlashPolicy(True, 'v5')
    return PodUnionFlashPolicy(False, None)
