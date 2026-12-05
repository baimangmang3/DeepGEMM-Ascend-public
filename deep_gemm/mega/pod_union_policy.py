from typing import Literal, NamedTuple


class PodUnionFlashPolicy(NamedTuple):
    combine_urma: bool
    union_sync: Literal['v5'] | None

    @property
    def backend(self) -> str:
        return (self.union_sync or 'v0') if self.combine_urma else 'mte'


def select_pod_union_flash_policy(num_tokens: int) -> PodUnionFlashPolicy:
    """Select a backend for the measured EP64 Flash cases on a POD Union."""
    if num_tokens < 1:
        raise ValueError('The number of input tokens per rank must be positive')
    if num_tokens in (128, 256):
        return PodUnionFlashPolicy(combine_urma=True, union_sync=None)
    if num_tokens in (512, 1024):
        return PodUnionFlashPolicy(combine_urma=True, union_sync='v5')
    return PodUnionFlashPolicy(combine_urma=False, union_sync=None)
