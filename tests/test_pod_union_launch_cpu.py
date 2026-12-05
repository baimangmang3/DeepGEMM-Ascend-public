"""CPU checks for the EP64 default policy and launcher receipts."""
from argparse import Namespace
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
HOST_IDS = [rank // 8 for rank in range(64)]
PORT_IDS = [rank // 8 + 12 for rank in range(64)]


def load_launcher():
    spec = spec_from_file_location('run_megamoe_ep64', ROOT / 'scripts/run_megamoe_ep64.py')
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


class TestDefaultCombine(unittest.TestCase):
    def setUp(self):
        package = ModuleType('deep_gemm')
        package.__path__ = [str(ROOT / 'deep_gemm')]
        mega = ModuleType('deep_gemm.mega')
        mega.__path__ = [str(ROOT / 'deep_gemm/mega')]
        torch = ModuleType('torch')
        torch.Tensor = object
        torch.device = lambda name: name
        torch.npu = SimpleNamespace(synchronize=Mock())
        dist = ModuleType('torch.distributed')
        dist.ProcessGroup = object
        dist.barrier = Mock()
        torch.distributed = dist

        def create_handle(*args):
            return SimpleNamespace(buffer=SimpleNamespace(nbytes=1024), buffer_ptrs=[],
                                   prepare_combine_urma=Mock(return_value=object()))

        self.native = SimpleNamespace(
            _mega_moe_block_n=256, SymmBuffer=Mock(side_effect=create_handle),
            fp8_fp4_mega_moe=Mock(),
            get_symm_buffer_size_for_mega_moe=Mock(return_value=(1024, lambda handle: (None,) * 13)),
        )
        package._C = self.native
        modules = patch.dict(sys.modules, {'deep_gemm': package, 'deep_gemm.mega': mega,
                                          'torch': torch, 'torch.distributed': dist})
        modules.start()
        self.addCleanup(modules.stop)
        self.inference = import_module('deep_gemm.mega.inference')
        self.dist = dist
        self.group = SimpleNamespace(
            size=lambda: 64, rank=lambda: 0,
            _get_backend=lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: 'hccl'))

    def launch(self, buffer, bs, **kwargs):
        self.inference.fp8_fp4_mega_moe(SimpleNamespace(size=lambda dim: bs), (), (), buffer, **kwargs)
        return self.native.fp8_fp4_mega_moe.call_args.args[-4:]

    def test_default_launch_uses_selected_backend_and_layout(self):
        for bs, backend, sync in ((32, False, 0), (64, False, 0), (128, True, 0),
                                  (256, True, 0), (512, True, 5), (1024, True, 5), (192, False, 0)):
            with self.subTest(bs=bs):
                buf, flag = self.inference.create_pod_union_flash_buffer(
                    self.group, bs, rank_hosts=HOST_IDS, union_port_ids=PORT_IDS)
                self.assertEqual(flag, backend)
                self.assertEqual(self.launch(buf, bs), (True if backend else None, None, backend, sync))
                self.assertEqual(buf.handle.prepare_combine_urma.call_count, int(backend))

    def test_v5_needs_ports_and_rejects_mismatched_batch(self):
        with self.assertRaisesRegex(ValueError, 'requires the physical Union port mapping'):
            self.inference.create_pod_union_flash_buffer(self.group, 512, rank_hosts=HOST_IDS)
        buf, _ = self.inference.create_pod_union_flash_buffer(
            self.group, 512, rank_hosts=HOST_IDS, union_port_ids=PORT_IDS)
        with self.assertRaisesRegex(ValueError, 'expects 512 tokens'):
            self.launch(buf, 511)
        self.native.fp8_fp4_mega_moe.assert_not_called()
        self.assertEqual(self.launch(buf, 512, combine_urma=False), (True, None, False, 5))

    def test_views_reuse_prepared_channels_without_collectives(self):
        base, _ = self.inference.create_pod_union_flash_buffer(self.group, 256, rank_hosts=HOST_IDS)
        self.dist.barrier.reset_mock()
        small, _ = self.inference.create_pod_union_flash_buffer(self.group, 32, rank_hosts=HOST_IDS, base=base)
        mid, _ = self.inference.create_pod_union_flash_buffer(self.group, 128, rank_hosts=HOST_IDS, base=base)
        self.dist.barrier.assert_not_called()
        self.assertIs(mid._urma_rows, base._urma_rows)
        self.assertEqual(self.launch(small, 32), (None, None, False, 0))
        self.assertEqual(self.launch(mid, 128), (True, None, True, 0))

    def test_unconfigured_workspace_preserves_explicit_choice(self):
        buf = self.inference.SymmBuffer(self.group, 384, 256, 6, 5120, 2304, num_shared_experts=1)
        self.assertEqual(self.launch(buf, 256), (None, None, False, 0))
        buf.prepare_combine_urma(HOST_IDS)
        self.assertEqual(self.launch(buf, 256, low_latency=True, combine_urma=True), (True, None, True, 0))


class TestLauncher(unittest.TestCase):
    def args(self, **kwargs):
        return Namespace(**(dict(hosts=list(range(8)), num_processes=8, num_tokens=[512],
                                 combine_policy='auto', union_port_order=None, timer=1) | kwargs))

    def test_auto_requires_mapping_only_for_v5(self):
        runner = load_launcher()
        def error(message):
            raise ValueError(message)

        parser = SimpleNamespace(error=error)
        with self.assertRaisesRegex(ValueError, 'V5 needs --union-port-order'):
            runner.configure_combine(self.args(), parser)
        for args, enabled in ((self.args(union_port_order=list(range(8))), True),
                              (self.args(num_tokens=[128, 256]), True),
                              (self.args(combine_policy='mte'), False)):
            runner.configure_combine(args, parser)
            self.assertEqual(args.ep64_flash_policy, enabled)

    def test_default_launcher_passes_the_policy_and_port_order_to_every_node(self):
        runner = load_launcher()
        args = self.args(union_port_order=list(range(8)), python='python3', routing='balanced',
                         env_file=None, port=8361, timeout=60)
        runner.configure_combine(args, SimpleNamespace(error=Mock(side_effect=ValueError)))
        job = Mock()
        job.poll.return_value = 0
        with TemporaryDirectory() as scratch:
            args.repo = scratch
            with patch.object(runner.subprocess, 'Popen', return_value=job) as start, \
                    patch.object(runner.subprocess, 'run'):
                runner.launch(args, Path(scratch), Path(scratch))
            self.assertEqual(start.call_count, 8)
            for call in start.call_args_list:
                self.assertIn('--ep64-flash-policy --union-port-order 0 1 2 3 4 5 6 7',
                              call.args[0][-1])

    def test_receipt_rejects_mte_for_selected_urma_case(self):
        runner = load_launcher()
        args = self.args(num_tokens=[128])
        runner.configure_combine(args, SimpleNamespace(error=Mock(side_effect=ValueError)))
        with TemporaryDirectory() as scratch:
            output = Path(scratch)
            for rank in range(64):
                stem = output / f'node{rank // 8:02d}' / 'case001_bs128_shared1' / f'rank{rank:04d}'
                stem.parent.mkdir(parents=True, exist_ok=True)
                for ext in ('csv', 'json'):
                    Path(f'{stem}_timer.{ext}').write_text('trace')
                receipt = Path(f'{stem}_combine.json')
                receipt.write_text(json.dumps(dict(rank=rank, bs=128, backend='v0', remote_rows=672,
                                                   expected_remote_rows=672)))
            runner.verify(args, output)
            receipt.write_text(json.dumps(dict(rank=63, bs=128, backend='mte', remote_rows=0,
                                               expected_remote_rows=0)))
            with self.assertRaisesRegex(RuntimeError, 'expected v0'):
                runner.verify(args, output)


if __name__ == '__main__':
    unittest.main()
