"""Exercise the EP64 batch sweep on CPU with the native launches stubbed."""

import ast
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import unittest


TEST_DIR = Path(__file__).resolve().parent

class FlashCombinePolicyTests(unittest.TestCase):
    def test_rank_topology(self):
        path = TEST_DIR.parent / 'deep_gemm/mega/inference.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                   n.name in ('_urma_rank_hosts', '_combine_peer_config')]
        scope = dict(Counter=Counter)
        exec(compile(ast.Module(body=helpers, type_ignores=[]), str(path), 'exec'), scope)
        peer_config = scope['_combine_peer_config']
        peers = [(host, True) for host in [42, 17] * 8]
        self.assertEqual(peer_config(peers), ([0, 1] * 8, True))
        peers[-1] = (17, False)
        self.assertEqual(peer_config(peers), ([0, 1] * 8, False))
        rank_hosts = scope['_urma_rank_hosts']
        self.assertEqual(rank_hosts(['local'] * 8), [])
        self.assertEqual(rank_hosts([42, 17] * 8), [0, 1] * 8)
        self.assertIsNone(rank_hosts(['local'] * 16))
        self.assertIsNone(rank_hosts([0] * 7 + [1] * 9))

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
            num_processes=8, low_latency=True, profile_timer=False, timer_dir=None,
            clock_align=False, skip_baseline=True, routing='uniform', rms_norm=False, rms_eps=None,
            out_dtype='bf16', skip_correctness=True, skip_prof=False, samples_dir=None,
            skip_baseline_timing=True, measure_timer=False,
            configs=[((5120, 2304), 384, 6, bs, 1, None, 10.0) for bs in (32, 64, 128, 256, 512, 1024)])
        scope['torch'].bf16 = object()
        with redirect_stdout(StringIO()):
            scope['test'](0, args)
        self.assertEqual(roots, [(None, 1024)])
        self.assertEqual(observed, [(bs, None, True) for bs in (32, 64, 128, 256, 512, 1024)])


if __name__ == '__main__':
    unittest.main()
