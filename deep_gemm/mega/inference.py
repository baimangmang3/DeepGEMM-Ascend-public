from collections.abc import Sequence
from typing import Literal

import torch
import torch.distributed as dist

from .. import _C
from .pod_union_policy import select_pod_union_flash_policy

BLOCK_N = _C._mega_moe_block_n


def _validate_union_mapping(mapping: tuple[int, ...], num_ranks: int) -> None:
    ports = mapping[::8]
    if (num_ranks not in (32, 64) or len(mapping) != num_ranks or len(set(ports)) != num_ranks // 8
            or tuple(port for port in ports for _ in range(8)) != mapping):
        raise ValueError('POD Union requires EP32 or EP64 and consecutive groups of eight ranks per port')


class SymmBuffer:
    """Shared storage for MegaMoE UBMEM pull/push.

    Routed input, intermediate and output buffers use separate rings with the same block capacity

    Each topk_idx entry is an expert in [0, num_experts) or -1 for an ignored route.
    Ignored routes do not contribute, regardless of their topk_weights value.
    Shape and capacity attributes describe the C++ layout and must not be modified.
    Registered allocations stay in the pool until process exit; destroy() does not free HBM.
    Allocation order and buffer/handle owner lifetimes must match across ranks.
    Use base to share one allocation across sequential configurations.
    Opt in to POD Union 4x4 with the physical Union port ID of each process-group rank.
    Use union_sync='v2' for an AIV1 drain, 'v3' for a rank-local barrier (default), 'v4' for fixed M-blocks,
    or 'v5' for bounded Combine lag with fixed M-blocks.
    All ranks must use the same mapping and mode. Views inherit both from their base.
    Data views borrow memory: keep a SymmBuffer owner alive until all accesses complete.
    Views become invalid when the last owner releases its lease, even if the views are retained
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str = 'swiglu',
                 base: 'SymmBuffer | None' = None,
                 *, union_port_ids: Sequence[int] | None = None,
                 union_sync: Literal['v2', 'v3', 'v4', 'v5'] | None = None):
        assert mma_type == 'fp8xfp4', 'Ascend MegaMoE currently supports only fp8xfp4'
        assert activation == 'swiglu', 'Ascend MegaMoE currently supports only swiglu'
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation

        port_ids = None if union_port_ids is None else tuple(union_port_ids)
        if union_sync not in (None, 'v2', 'v3', 'v4', 'v5'):
            raise ValueError("union_sync must be 'v2', 'v3', 'v4' or 'v5'")
        sync_mode = {None: 0, 'v2': 2, 'v3': 3, 'v4': 4, 'v5': 5}[union_sync]
        if base is not None:
            if port_ids is not None and port_ids != base._union_port_ids:
                raise ValueError('POD Union port mapping must match the base buffer')
            if sync_mode and sync_mode != base._union_sync_mode:
                raise ValueError('POD Union sync mode must match the base buffer')
            port_ids = base._union_port_ids
            sync_mode = base._union_sync_mode
        elif port_ids is not None and union_sync is None:
            sync_mode = 3
        if port_ids is None and sync_mode:
            raise ValueError('union_sync requires the physical port mapping in union_port_ids')
        if port_ids is not None:
            _validate_union_mapping(port_ids, group.size())
        self._union_port_ids = port_ids
        self._union_sync_mode = sync_mode
        self._default_combine_urma = False
        self._policy_num_tokens = None
        self._urma_hosts = None if base is None else base._urma_hosts
        self._urma_rows = None if base is None else base._urma_rows

        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts, sync_mode)
        if base is None:
            rank_idx = group.rank()
            self.handle = _C.SymmBuffer(rank_idx, group.size(),
                                        group._get_backend(torch.device('npu')).get_hccl_comm_name(rank_idx), num_bytes)
            self.buffer = self.handle.buffer
            torch.npu.synchronize()
            dist.barrier(group)
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, 'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, f'Requires {num_bytes} bytes, but the base buffer has {base.buffer.nbytes}'
            # Shared scratch must be used in order, with inputs refilled for each layout
            self.buffer = base.buffer
            self.handle = base.handle

        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count) = slice_input_buffers(self.handle)

    def destroy(self) -> None:
        """Drop this owner's references; views require another live owner of the allocation."""
        self.handle = None
        self.buffer = None
        self.group = None
        self._urma_rows = self._urma_hosts = None
        self.x = self.x_sf = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        self._expert_recv_count = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    def prepare_combine_urma(self, rank_hosts: list[int] | None = None) -> torch.Tensor:
        """Collectively prepare LL Combine channels. For multi-host EP, pass the same host-ID list on all ranks.

        Hosts must have equal rank counts. Local EP8 may omit the list to use the intra-host CTP path.
        """
        assert self.handle is not None
        hosts = () if rank_hosts is None else tuple(rank_hosts)
        rows = self.handle.prepare_combine_urma(list(hosts))
        dist.barrier(self.group)
        self._urma_hosts, self._urma_rows = hosts, rows
        return rows

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes


def create_pod_union_flash_buffer(
    group: dist.ProcessGroup,
    num_tokens: int,
    *,
    union_port_ids: Sequence[int] | None = None,
    rank_hosts: Sequence[int],
    base: SymmBuffer | None = None,
) -> tuple[SymmBuffer, bool]:
    """Allocate an EP64 Flash workspace with the default Combine strategy.

    All ranks must call this collectively with the same token count and mappings.
    Pass the physical port mapping when the selected strategy uses V5.
    Reuse a buffer for the same active per-rank token count. Views may borrow
    a base with the same layout and sufficient capacity when ordered on one stream.
    Prepare the base channels collectively before deriving views in different orders.
    """
    if group.size() != 64:
        raise ValueError('The POD Union Flash policy requires EP64')
    policy = select_pod_union_flash_policy(num_tokens)
    ports, hosts = None if union_port_ids is None else tuple(union_port_ids), tuple(rank_hosts)
    if ports is not None:
        _validate_union_mapping(ports, group.size())
    if policy.union_sync and ports is None:
        raise ValueError(f'EP64 Flash BS{num_tokens} requires the physical Union port mapping')
    _validate_union_mapping(hosts, group.size())
    if base is not None and base._union_sync_mode != (5 if policy.union_sync else 0):
        raise ValueError('The EP64 Flash workspace layout must match its base')
    buffer = SymmBuffer(
        group, num_experts=384, num_max_tokens_per_rank=num_tokens, num_topk=6,
        hidden=5120, intermediate_hidden=2304, num_shared_experts=1,
        union_port_ids=ports if policy.union_sync else None, union_sync=policy.union_sync, base=base,
    )
    if policy.combine_urma:
        if buffer._urma_hosts is None:
            buffer.prepare_combine_urma(list(hosts))
        elif buffer._urma_hosts != hosts:
            buffer.destroy()
            raise ValueError('The EP64 Flash host mapping must match the prepared base')
    buffer._default_combine_urma = policy.combine_urma
    buffer._policy_num_tokens = num_tokens
    return buffer, policy.combine_urma


def _transform_weight_nz(t: torch.Tensor) -> torch.Tensor:
    # FP4 uses 16 packed bytes per K32 group; FP8 uses 32
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 else 32
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _interleave_weights(t: torch.Tensor) -> torch.Tensor:
    # Gate/up pairs occupy one BLOCK_N block in both weight data and scale factors
    assert t.dim() in (2, 3)
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0 and half % gran == 0
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_weights(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    # Internal dequant emits FP4 values divided by 64, so compensate once in the weight layout
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError('FP4 weight scale exponent must be 0..248 or 255')
    # Exponent 0 represents 2^-127; only 255 is a special value
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu'
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform routed FP4 or shared FP8 (weight, scale) pairs"""
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), 'Ascend MegaMoE requires FP4/FP8 weight-scale pairs'
    assert len(l1_weights) == len(l2_weights) == 2
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    assert l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)
    assert l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)
    assert l1_w.dtype == l2_w.dtype
    assert l1_w.dtype in (torch.int8, torch.float8_e4m3fn)
    assert l1_sf.dtype == l2_sf.dtype == torch.int16
    assert l1_w.size(-1) * (2 if l1_w.dtype == torch.int8 else 1) == l1_sf.size(-1) * 64
    assert l2_w.size(-1) * (2 if l2_w.dtype == torch.int8 else 1) == l2_sf.size(-1) * 64
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l2_w = _reshape_weights(l2_w)
    l2_sf = _reshape_weights(l2_sf).transpose(-1, -2).contiguous()
    l1_w, l2_w = _transform_weight_nz(l1_w), _transform_weight_nz(l2_w)
    if l1_w.dtype == torch.int8:
        l1_sf = _scale_fp4_weight_sf(l1_sf)
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return (l1_w, l1_sf), (l2_w, l2_sf)


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                     recipe: tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: float | None = None,
                     fast_math: bool = True,
                     rms_weight: torch.Tensor | None = None,
                     *, rms_eps: float | None = None,
                     low_latency: bool | None = None,
                     timer: torch.Tensor | None = None,
                     combine_urma: bool | None = None) -> None:
    """Combine into BF16/FP32 y, optionally applying FP32 RMSNorm with matching rms_weight.

    If `low_latency` is specified, all ranks in the group must pass the same value;
    `low_latency=True` requires `y.size(0) <= 4096` with unique experts per token.
    Pass a rank-local buffer from `deep_gemm.mega.timer.allocate_timer(y.device)`
    to record a pipeline trace. Keep it alive until stream completion.
    Experimental EP8/16/32/64 LL calls can select `combine_urma=True` after collectively
    preparing channels on the buffer. All ranks must use the same backend.
    With combine_urma omitted, use the EP64 Flash workspace strategy when configured.
    It fixes the active token count at creation and selects low latency by default.
    Buffers configured with union_port_ids through SymmBuffer require low_latency=True.
    """
    assert sym_buffer.buffer is not None and sym_buffer.handle is not None
    if sym_buffer._policy_num_tokens is not None:
        if y.size(0) != sym_buffer._policy_num_tokens:
            raise ValueError(f'EP64 Flash workspace expects {sym_buffer._policy_num_tokens} tokens per rank, got {y.size(0)}')
        if low_latency is None and (sym_buffer._default_combine_urma or sym_buffer._union_sync_mode):
            low_latency = True
    if combine_urma is None:
        combine_urma = sym_buffer._default_combine_urma
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.handle,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        recipe,
        activation, activation_clamp,
        fast_math,
        rms_weight, rms_eps, low_latency, timer, combine_urma, sym_buffer._union_sync_mode
    )
