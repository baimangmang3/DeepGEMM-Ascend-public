import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).parents[1] / 'deep_gemm' / 'mega' / 'pod_union_policy.py'
spec = importlib.util.spec_from_file_location('pod_union_policy', path)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class TestPodUnionFlashPolicy(unittest.TestCase):
    def test_measured_cases(self):
        for bs, expected in (
            (32, (False, None)), (64, (False, None)),
            (128, (True, None)), (256, (True, None)),
            (512, (True, 'v5')), (1024, (True, 'v5')),
        ):
            with self.subTest(bs=bs):
                self.assertEqual(policy.select_pod_union_flash_policy(bs), expected)

    def test_other_sizes_keep_mte(self):
        for bs in (1, 65, 192, 768, 4096):
            with self.subTest(bs=bs):
                self.assertEqual(policy.select_pod_union_flash_policy(bs), (False, None))

    def test_invalid_size(self):
        for bs in (0, -1):
            with self.subTest(bs=bs), self.assertRaises(ValueError):
                policy.select_pod_union_flash_policy(bs)


if __name__ == '__main__':
    unittest.main()
