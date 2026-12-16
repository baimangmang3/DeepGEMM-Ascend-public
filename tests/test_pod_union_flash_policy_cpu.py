"""Exercise the EP64 batch sweep on CPU with the native launches stubbed."""

import ast
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Sequence
import unittest
from unittest.mock import Mock


TEST_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'pod_union_policy', TEST_DIR.parent / 'deep_gemm/mega/pod_union_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class FlashCombinePolicyTests(unittest.TestCase):
    def test_rank_topology(self):
        path = TEST_DIR.parent / 'deep_gemm/mega/inference.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_urma_rank_hosts')
        scope = dict(Counter=Counter)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), 'exec'), scope)
        rank_hosts = scope['_urma_rank_hosts']
        self.assertEqual(rank_hosts(['local'] * 8), [])
        self.assertEqual(rank_hosts([42, 17] * 8), [0, 1] * 8)
        self.assertIsNone(rank_hosts(['local'] * 16))
        self.assertIsNone(rank_hosts([0] * 7 + [1] * 9))

    def test_mte_reference_skips_urma_prepare(self):
        path = TEST_DIR.parent / 'deep_gemm/mega/inference.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        tree.body = [node for node in tree.body if getattr(node, 'name', '') in ('_urma_rank_hosts', 'SymmBuffer')]
        group = Mock()
        group.rank.return_value, group.size.return_value = 17, 32
        hosts = [rank // 8 for rank in range(32)]
        dist, torch, native = Mock(), Mock(dtype=object), Mock()

        def gather_hosts(out, local, group):
            out[:] = hosts

        dist.all_gather_object.side_effect = gather_hosts
        native.SymmBuffer.side_effect = lambda *args: Mock(buffer=SimpleNamespace(nbytes=1024))
        native.get_symm_buffer_size_for_mega_moe.return_value = (1024, lambda handle: (object(),) * 15)
        scope = dict(Counter=Counter, Path=Mock(), Literal=Literal, Sequence=Sequence, torch=torch, dist=dist,
                     _C=native, AUTO_WORKSPACE=policy.AUTO_WORKSPACE, has_urma_octets=lambda *_: True)
        exec(compile(tree, str(path), 'exec'), scope)
        Buffer = scope['SymmBuffer']
        args = (group, 192, 1024, 6, 5120, 2304, 1)
        auto = Buffer(*args)
        ref = Buffer(*args, prepare_urma=False)
        view = Buffer(*args, base=auto)

        auto.handle.prepare_combine_urma.assert_called_once_with(hosts)
        ref.handle.prepare_combine_urma.assert_not_called()
        self.assertIsNone(ref._combine_urma_rows)
        self.assertIs(view.handle, auto.handle)
        self.assertIs(view._combine_urma_rows, auto._combine_urma_rows)
        dist.all_gather_object.assert_called_once()
        self.assertEqual(torch.npu.synchronize.call_count, 2)
        self.assertEqual(dist.barrier.call_count, 2)

        # Opting out of eager setup does not disable later collective preparation.
        rows = ref.prepare_combine_urma(hosts)
        ref.handle.prepare_combine_urma.assert_called_once_with(hosts)
        self.assertIs(ref._combine_urma_rows, rows)

    def test_ll_matrix_reuses_one_v0_workspace(self):
        source = (TEST_DIR / 'test_mega_moe.py').read_text(encoding='utf-8')
        main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'test')
        roots, observed = [], []
        group = object()

        class Buffer:
            def __init__(self, group, experts, capacity, topk, hidden, intermediate,
                         num_shared_experts, base=None, *, union_sync=None, union_port_ids=None):
                self.sync = base.sync if base else union_sync
                self.capacity = capacity
                if base is None:
                    roots.append((self.sync, capacity))
                    self.port_ids = union_port_ids
                else:
                    assert base.capacity >= capacity

            def destroy(self):
                pass

        class Case:
            def __init__(self, group, hidden, intermediate, experts, topk, capacity, shared, *, base, **kwargs):
                self.buffer = Buffer(group, experts, capacity, topk, hidden, intermediate, shared, base)
                self.combine_urma = False

            def create_inputs(self, tokens):
                self.tokens = tokens

            def run_fused(self, **kwargs):
                pass

            def destroy(self):
                self.buffer.destroy()

        native = SimpleNamespace(
            get_symm_buffer_size_for_mega_moe=lambda _ep, _experts, capacity, *args: (capacity, None),
            set_dry_run=lambda _: None)
        scope = dict(
            init_dist=lambda *_: (0, 64, group),
            deep_gemm=SimpleNamespace(_C=native, SymmBuffer=Buffer),
            dist=SimpleNamespace(barrier=lambda _: None, destroy_process_group=lambda: None),
            torch=SimpleNamespace(npu=SimpleNamespace(empty_cache=lambda: None)),
            groupby=groupby, MegaMoECase=Case, dist_print=lambda *args, **kwargs: None,
            benchmark=lambda case, *args, **kwargs: observed.append(
                (case.tokens, case.buffer.sync, kwargs["low_latency"])))
        exec(compile(ast.Module(body=[main], type_ignores=[]), 'test_mega_moe.py', 'exec'), scope)
        args = SimpleNamespace(
            num_processes=8, low_latency=True, combine_policy='auto', profile_timer=False, timer_dir=None,
            clock_align=False, skip_baseline=True, routing='uniform', rms_norm=False, rms_eps=None,
            out_dtype='bf16', skip_correctness=True, skip_prof=False, samples_dir=None,
            skip_baseline_timing=True, measure_timer=False,
            configs=[((5120, 2304), 384, 6, bs, 1, None, 10.0) for bs in (32, 64, 128, 256, 512, 1024)])
        scope['torch'].bf16 = object()
        with redirect_stdout(StringIO()):
            scope['test'](0, args)
        self.assertEqual(roots, [(None, 1024)])
        self.assertEqual(observed, [(bs, None, True) for bs in (32, 64, 128, 256, 512, 1024)])

    def test_default_is_limited_to_the_supported_shape(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=None)
        select = policy.select_pod_union_flash_policy
        self.assertEqual(select(1024, **flash).backend, 'auto')
        self.assertEqual(select(1024, **flash, force_mte=True).backend, 'mte')
        for changes in ({'ep': 32}, {'local_ranks': 4}, {'hidden': 7168}, {'shared': 0}, {'low_latency': False}):
            with self.subTest(changes=changes):
                self.assertEqual(select(1024, **(flash | changes)).backend, 'mte')
        for bs in (0, 192, 768, 4096):
            with self.subTest(bs=bs):
                self.assertEqual(select(bs, **flash).backend, 'auto')


if __name__ == '__main__':
    unittest.main()
