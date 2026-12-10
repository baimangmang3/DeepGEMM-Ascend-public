"""Small installed-wheel checks on one NPU; also use --moe-only with torchrun.

Run from outside the checkout, with the complete package and both standalone
wheels installed. Helpers come from this checkout; implementations come from
the installed packages, never from a sys.modules replacement.
"""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch_npu
import deep_gemm as full
import deep_gemm_mega_mhc as mhc
import deep_gemm_mega_moe as moe

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_mega_mhc as mhc_helpers


def check_mhc_and_gemm():
    # MegaMHC's existing kernel contract is 32 AI cores, including on a
    # device exposing more cores. Runtime controls are package-local.
    previous_cores = [module.get_num_sms() for module in (full, mhc)]
    for module in (full, mhc):
        module.set_num_sms(32)
    for tokens, layout in ((1, 'row'), (65, 'col')):
        inputs, _ = mhc_helpers.make_inputs(tokens, 4096, 2026)
        actual = mhc_helpers.make_outputs(inputs, layout)
        expected = mhc_helpers.make_outputs(inputs, layout)
        mhc.mega_mhc(**inputs, **actual)
        full.mega_mhc(**inputs, **expected)
        torch.npu.synchronize()
        mhc_helpers.assert_bitwise_equal(actual, expected, (tokens, layout))
        reference = mhc_helpers.mhc_reference(**inputs, sf_layout=layout)
        mhc_helpers.check_correctness(mhc_helpers.logical_outputs(actual), reference, (tokens, layout))
    for module, count in zip((full, mhc), previous_cores):
        module.set_num_sms(count)
    a = torch.randn((64, 256), device='npu', dtype=torch.bfloat16)
    b = torch.randn((256, 256), device='npu', dtype=torch.bfloat16)
    output = torch.empty((64, 256), device='npu', dtype=torch.bfloat16)
    full.bf16_gemm_nt(a, b, output)
    torch.npu.synchronize()
    ref = (a.float() @ b.float().T).bfloat16()
    from utils import calc_diff
    assert calc_diff(output, ref) < 1e-5
    print('PASS: standalone MHC vs full/reference; full BF16 GEMM', flush=True)


def check_moe():
    for module in (full, moe):
        module.set_num_sms(32)
    group = dist.group.WORLD
    rank, world = group.rank(), group.size()
    # Keep both implementations alive on the SAME communicator to exercise
    # HCCL registration-tag and native allocation-pool independence.
    buffers = [module.SymmBuffer(group, 4 * world, 64, 2, 1024, 512)
               for module in (full, moe)]
    def fp4(shape, seed):
        torch.npu.manual_seed(seed)
        data = torch.randint(-128, 128, (*shape[:-1], shape[-1] // 2),
                             dtype=torch.int8, device='npu')
        scale = torch.full((*shape[:-1], shape[-1] // 32), 123,
                           dtype=torch.uint8, device='npu').view(torch.int16)
        return data, scale

    l1 = fp4((4, 1024, 1024), 20000 + rank)
    l2 = fp4((4, 1024, 512), 21000 + rank)
    weights = [module.transform_weights_for_mega_moe(l1, l2) for module in (full, moe)]
    for low_latency in (True, False):
        for tokens in (1, 33):
            torch.npu.manual_seed(22000 + rank)
            x = torch.randn((tokens, 1024), dtype=torch.bfloat16, device='npu').to(torch.float8_e4m3fn)
            sf = torch.full((tokens, 1024 // 32), 127, dtype=torch.uint8, device='npu').view(torch.int16)
            indices = (torch.arange(tokens * 2, device='npu', dtype=torch.int64).reshape(tokens, 2)
                       + rank * 2) % (4 * world)
            scores = torch.full((tokens, 2), 0.5, dtype=torch.float32, device='npu')
            outputs = []
            for module, buffer, (w1, w2) in zip((full, moe), buffers, weights):
                buffer.x[:tokens].copy_(x)
                buffer.x_sf[:tokens].copy_(sf)
                buffer.topk_idx[:tokens].copy_(indices)
                buffer.topk_weights[:tokens].copy_(scores)
                output = torch.empty((tokens, 1024), dtype=torch.bfloat16, device='npu')
                module.fp8_fp4_mega_moe(output, w1, w2, buffer,
                                       activation_clamp=7.0, low_latency=low_latency)
                torch.npu.synchronize()
                outputs.append(output)
            from utils import calc_diff
            assert calc_diff(outputs[1], outputs[0]) < 5e-6
            assert torch.isfinite(outputs[1]).all() and outputs[1].float().abs().sum() > 0
    for buffer in buffers:
        buffer.destroy()
    print(f'PASS: rank {rank}/{world} standalone MoE vs full, LL/non-LL, shared communicator', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--moe-only', action='store_true')
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    if not args.moe_only:
        check_mhc_and_gemm()
    with tempfile.TemporaryDirectory() as temporary:
        options = dict(backend='hccl', timeout=timedelta(seconds=180))
        if 'RANK' not in os.environ:
            options.update(init_method=f'file://{temporary}/rendezvous', rank=0, world_size=1)
        dist.init_process_group(**options)
        try:
            check_moe()
        finally:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
