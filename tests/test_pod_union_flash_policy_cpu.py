"""Exercise the EP64 batch sweep on CPU with the native launches stubbed."""

import ast
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import unittest


TEST_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'pod_union_policy', TEST_DIR.parent / 'deep_gemm/mega/pod_union_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class FlashCombinePolicyTests(unittest.TestCase):
    def launch_matrix(self, routing, batches, *, capacity=None, rms_norm=False, out_dtype="bfloat16"):
        source = (TEST_DIR / 'test_mega_moe.py').read_text(encoding='utf-8')
        main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'test')
        roots, observed, prepared = [], [], []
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

            def prepare_combine_urma(self, hosts):
                prepared.append((self.sync, tuple(hosts)))
                if self.sync:
                    assert self.port_ids == hosts

            def destroy(self):
                pass

        class Case:
            def __init__(self, group, hidden, intermediate, experts, topk, capacity, shared, *, base, **kwargs):
                self.buffer = Buffer(group, experts, capacity, topk, hidden, intermediate, shared, base)
                self.combine_urma = False
                self.reference_capacity = capacity

            def create_inputs(self, tokens):
                assert tokens <= self.reference_capacity
                self.tokens = tokens

            def run_fused(self, **kwargs):
                pass

            def destroy(self):
                self.buffer.destroy()

        native = SimpleNamespace(
            # Model the smaller M128 workspace so mixed batches can start on the smaller-capacity V0 view.
            get_symm_buffer_size_for_mega_moe=lambda _ep, _experts, capacity, *args: (
                capacity // 2 if args[-1] == 6 else 256 + capacity, None),
            set_dry_run=lambda _: None)
        scope = dict(
            select_pod_union_flash_policy=policy.select_pod_union_flash_policy,
            init_dist=lambda *_: (0, 64, group),
            deep_gemm=SimpleNamespace(_C=native, SymmBuffer=Buffer),
            dist=SimpleNamespace(barrier=lambda _: None, destroy_process_group=lambda: None),
            torch=SimpleNamespace(npu=SimpleNamespace(empty_cache=lambda: None)),
            groupby=groupby, MegaMoECase=Case, dist_print=lambda *args, **kwargs: None,
            benchmark=lambda case, *args, **kwargs: observed.append(
                (case.tokens, case.buffer.sync, case.combine_urma)))
        exec(compile(ast.Module(body=[main], type_ignores=[]), 'test_mega_moe.py', 'exec'), scope)
        args = SimpleNamespace(
            num_processes=8, low_latency=True, combine_policy='auto', profile_timer=False, timer_dir=None,
            clock_align=False, skip_baseline=True, routing=routing, rms_norm=rms_norm, rms_eps=None,
            out_dtype=out_dtype, skip_correctness=True, skip_prof=False, samples_dir=None,
            skip_baseline_timing=True, measure_timer=False,
            configs=[((5120, 2304), 384, 6, bs, 1, capacity, 10.0) for bs in batches])
        setattr(scope['torch'], out_dtype, object())
        with redirect_stdout(StringIO()):
            scope['test'](0, args)
        return roots, prepared, observed

    def test_uniform_matrix_keeps_v0_at_256(self):
        roots, prepared, observed = self.launch_matrix('uniform', (32, 64, 128, 256, 512, 1024))
        self.assertEqual(roots, [(None, 256), ('v5', 1024)])
        hosts = tuple(rank // 8 for rank in range(64))
        self.assertEqual(prepared, [(None, hosts), ('v5', hosts)])
        self.assertEqual(observed, [(32, None, False), (64, None, False), (128, None, False),
                                    (256, None, True), (512, 'v5', True), (1024, 'v5', True)])

    def test_balanced_matrix_uses_m128_for_bs256(self):
        roots, prepared, observed = self.launch_matrix('balanced', (32, 64, 128, 256, 512, 1024))
        hosts = tuple(rank // 8 for rank in range(64))
        self.assertEqual(roots, [(None, 128), ('v5-m128', 256), ('v5', 1024)])
        self.assertEqual(prepared, [('v5-m128', hosts), ('v5', hosts)])
        self.assertEqual(observed, [(32, None, False), (64, None, False), (128, None, False),
                                    (256, 'v5-m128', True), (512, 'v5', True), (1024, 'v5', True)])

    def test_mixed_batches_cover_the_largest_reference_capacity(self):
        roots, _, observed = self.launch_matrix('balanced', (64, 256))
        self.assertEqual(roots, [(None, 64), ('v5-m128', 256)])
        self.assertEqual(observed, [(64, None, False), (256, 'v5-m128', True)])

    def test_capacity_and_output_format_keep_v0_at_256(self):
        for kwargs in ({'capacity': 512}, {'rms_norm': True}, {'out_dtype': 'float32'}):
            with self.subTest(options=kwargs):
                _, _, observed = self.launch_matrix('balanced', (256,), **kwargs)
                self.assertEqual(observed, [(256, None, True)])

    def test_default_is_limited_to_the_supported_shape(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=None)
        select = policy.select_pod_union_flash_policy
        self.assertEqual(select(256, **flash, routing='balanced').backend, 'v5-m128')
        self.assertEqual(select(256, **flash, routing='skew').backend, 'v0')
        self.assertEqual(select(256, **flash, routing='balanced', force_mte=True).backend, 'mte')
        self.assertEqual(select(1024, **flash).backend, 'v5')
        self.assertEqual(select(1024, **flash, force_mte=True).backend, 'mte')
        for changes in ({'ep': 32}, {'local_ranks': 4}, {'hidden': 7168}, {'shared': 0}, {'low_latency': False}):
            with self.subTest(changes=changes):
                self.assertEqual(select(1024, **(flash | changes)).backend, 'mte')
        for bs in (0, 192, 768, 4096):
            with self.subTest(bs=bs):
                self.assertEqual(select(bs, **flash).backend, 'mte')


if __name__ == '__main__':
    unittest.main()
