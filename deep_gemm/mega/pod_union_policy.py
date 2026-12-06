from typing import Literal, NamedTuple


POD_UNION_SYNC_MODES = {None: 0, 'v2': 2, 'v3': 3, 'v4': 4, 'v5': 5, 'v5-m128': 6}


class PodUnionFlashPolicy(NamedTuple):
    combine_urma: bool
    union_sync: Literal['v5', 'v5-m128'] | None

    @property
    def union_sync_mode(self) -> int:
        return POD_UNION_SYNC_MODES[self.union_sync]

    @property
    def backend(self) -> str:
        return (self.union_sync or 'v0') if self.combine_urma else 'mte'


def select_pod_union_flash_policy(num_tokens: int, *, ep: int, local_ranks: int,
                                  hidden: int, intermediate_hidden: int, experts: int,
                                  topk: int, shared: int, low_latency: bool | None,
                                  force_mte: bool = False, routing: str | None = None,
                                  capacity: int | None = None) -> PodUnionFlashPolicy:
    if (force_mte or low_latency is False or
            (ep, local_ranks, hidden, intermediate_hidden, experts, topk, shared)
            != (64, 8, 5120, 2304, 384, 6, 1)):
        return PodUnionFlashPolicy(False, None)
    if num_tokens == 256:
        # 两个来源组能各填满 M128 时才自动走分组，随机路由沿用 V0。
        return PodUnionFlashPolicy(True, 'v5-m128' if routing == 'balanced' and capacity in (None, 256) else None)
    if num_tokens in (512, 1024):
        return PodUnionFlashPolicy(True, 'v5')
    return PodUnionFlashPolicy(False, None)
