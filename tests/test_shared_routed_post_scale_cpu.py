"""Verify the SGLang keyword and the existing Python-to-native call contract."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest


def load_wrapper(native):
    source = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'mega' / 'inference.py'
    definition = next(node for node in ast.parse(source.read_text(encoding='utf-8')).body
                      if isinstance(node, ast.FunctionDef) and node.name == 'fp8_fp4_mega_moe')
    module = ast.Module(body=[definition], type_ignores=[])
    namespace = {'_C': native, 'torch': SimpleNamespace(Tensor=object), 'SymmBuffer': object}
    exec(compile(module, str(source), 'exec'), namespace)
    return namespace[definition.name]


class SharedRoutedPostScaleTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.wrapper = load_wrapper(SimpleNamespace(fp8_fp4_mega_moe=lambda *args: self.calls.append(args)))
        self.buffer = SimpleNamespace(
            buffer=object(), handle=SimpleNamespace(buffer_ptrs=[123]),
            group=SimpleNamespace(rank=lambda: 0), num_max_tokens_per_rank=1024,
            num_experts=384, num_topk=6, hidden=5120, intermediate_hidden=2304,
            num_shared_experts=1, _union_sync_mode=0)

    def test_existing_keywords_keep_their_native_positions(self):
        callback = object()
        self.wrapper('out', 'l1', 'l2', self.buffer, low_latency=True, timer='timer',
                     combine_urma=True, before_launch=callback)
        self.assertEqual(self.calls[0][-6:], (True, 'timer', True, 0, callback, None))

    def test_sglang_explicit_scales_reach_native(self):
        param = inspect.signature(self.wrapper).parameters['shared_routed_post_scale']
        self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
        for scale in (0.0, 1.0, 2.5):
            with self.subTest(scale=scale):
                self.wrapper('out', 'l1', 'l2', self.buffer, shared_l1_weights='shared_l1',
                             shared_l2_weights='shared_l2', low_latency=True, shared_routed_post_scale=scale)
                args = self.calls[-1]
                self.assertEqual(args[3:5], ('shared_l1', 'shared_l2'))
                self.assertEqual(args[-6:], (True, None, False, 0, None, scale))


if __name__ == '__main__':
    unittest.main()
