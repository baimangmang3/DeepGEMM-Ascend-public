import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class DispatchUrmaApiTest(unittest.TestCase):
    def setUp(self):
        package = ModuleType("stub_deep_gemm")
        package.__path__ = []
        mega = ModuleType("stub_deep_gemm.mega")
        mega.__path__ = []
        torch = ModuleType("torch")
        torch.__path__ = []
        dist = ModuleType("torch.distributed")
        torch.Tensor, dist.ProcessGroup = object, object
        torch.device = lambda name: name
        torch.npu = SimpleNamespace(synchronize=Mock())
        dist.barrier = Mock()
        handle = SimpleNamespace(buffer=SimpleNamespace(nbytes=256), buffer_ptrs=[0] * 64)
        self.native = package._C = SimpleNamespace(
            _mega_moe_block_n=256,
            SymmBuffer=Mock(return_value=handle),
            get_symm_buffer_size_for_mega_moe=Mock(return_value=(256, lambda _: [None] * 13)),
            fp8_fp4_mega_moe=Mock(),
        )
        source = Path(__file__).resolve().parents[1] / "deep_gemm" / "mega" / "inference.py"
        spec = importlib.util.spec_from_file_location("stub_deep_gemm.mega.inference", source)
        self.interface = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"stub_deep_gemm": package, "stub_deep_gemm.mega": mega,
                                      "torch": torch, "torch.distributed": dist}):
            spec.loader.exec_module(self.interface)
        self.group = SimpleNamespace(
            rank=lambda: 0, size=lambda: 64,
            _get_backend=lambda _: SimpleNamespace(get_hccl_comm_name=lambda _: "test"),
        )

    def make_buffer(self, **kwargs):
        return self.interface.SymmBuffer(self.group, 384, 1024, 6, 5120, 2304, 1, **kwargs)

    def test_default_and_explicit_mode_forward_to_native(self):
        self.make_buffer()
        self.assertIs(self.native.get_symm_buffer_size_for_mega_moe.call_args.args[-1], False)
        self.assertIs(self.native.SymmBuffer.call_args.args[-1], False)
        self.make_buffer(dispatch_urma_write=True)
        self.assertEqual(self.native.get_symm_buffer_size_for_mega_moe.call_args.args[-2:], (0, True))
        self.assertIs(self.native.SymmBuffer.call_args.args[-1], True)

    def test_views_inherit_owner_and_reject_conflicting_mode(self):
        base = self.make_buffer(dispatch_urma_write=True)
        view = self.make_buffer(base=base)
        self.assertTrue(view.dispatch_urma_write)
        self.assertIs(view.handle, base.handle)
        self.assertEqual(self.native.SymmBuffer.call_count, 1)
        with self.assertRaisesRegex(ValueError, "match the base"):
            self.make_buffer(base=base, dispatch_urma_write=False)

    def test_enabled_mode_requires_ep64_without_pod_union(self):
        with self.assertRaisesRegex(ValueError, "POD Union"):
            self.make_buffer(dispatch_urma_write=True, union_port_ids=[r // 8 for r in range(64)])
        self.group.size = lambda: 32
        with self.assertRaisesRegex(ValueError, "EP64"):
            self.make_buffer(dispatch_urma_write=True)
        self.native.SymmBuffer.assert_not_called()

    def test_trace_and_combine_remain_independent(self):
        base = self.make_buffer(dispatch_urma_write=True)
        run = self.interface.fp8_fp4_mega_moe
        with self.assertRaisesRegex(ValueError, "low_latency=True"):
            run(object(), (), (), base)
        with self.assertRaisesRegex(ValueError, "timer"):
            run(object(), (), (), base, low_latency=True, timer=object())
        self.native.fp8_fp4_mega_moe.assert_not_called()
        trace = object()
        run(object(), (), (), base, low_latency=True, dispatch_phase_trace=trace)
        self.assertEqual(self.native.fp8_fp4_mega_moe.call_args.args[-5:], (None, False, 0, None, trace))
        run(object(), (), (), base, low_latency=True, combine_urma=True)
        self.assertEqual(self.native.fp8_fp4_mega_moe.call_args.args[-5:], (None, True, 0, None, None))
        run(object(), (), (), base, low_latency=True, combine_urma=True, dispatch_phase_trace=trace)
        self.assertEqual(self.native.fp8_fp4_mega_moe.call_args.args[-5:], (None, True, 0, None, trace))

    def test_combine_urma_prepares_collectively_on_dispatch_buffer(self):
        base = self.make_buffer(dispatch_urma_write=True)
        view = self.make_buffer(base=base)
        hosts = [r // 8 for r in range(64)]
        rows = object()
        base.handle.prepare_combine_urma = Mock(return_value=rows)
        self.interface.dist.barrier.reset_mock()
        self.assertIs(view.prepare_combine_urma(hosts), rows)
        base.handle.prepare_combine_urma.assert_called_once_with(hosts)
        self.interface.dist.barrier.assert_called_once_with(self.group)

    def test_ordinary_timer_remains_supported(self):
        base = self.make_buffer()
        timer = object()
        self.interface.fp8_fp4_mega_moe(object(), (), (), base, timer=timer)
        self.assertEqual(self.native.fp8_fp4_mega_moe.call_args.args[-5:], (timer, False, 0, None, None))
        with self.assertRaisesRegex(ValueError, "requires Dispatch URMA WRITE"):
            self.interface.fp8_fp4_mega_moe(object(), (), (), base, dispatch_phase_trace=object())


if __name__ == "__main__":
    unittest.main()
