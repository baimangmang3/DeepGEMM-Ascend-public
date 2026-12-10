"""Run with both Ascend wheels installed. Each import order needs a fresh process."""
import importlib
from pathlib import Path
import subprocess
import sys
import unittest


def check_order(names):
    first, second = map(importlib.import_module, names)
    for package in (first, second):
        root = Path(package.__file__).resolve().parent
        assert root.name == package.__name__
        assert Path(package._C.__file__).resolve().parent == root
        assert (root / "include/deep_gemm/mega_moe.hpp").is_file()
        assert package.fp8_fp4_mega_moe.__module__.startswith(package.__name__ + ".")
    assert first._C.SymmBuffer is not second._C.SymmBuffer
    assert not isinstance(first.epilogue.Identity(), second.epilogue.Epilogue)
    first.use_deterministic_algorithms(True)
    second.use_deterministic_algorithms(False)
    assert first.get_deterministic_algorithms()
    assert not second.get_deterministic_algorithms()


class PodCoexistenceTest(unittest.TestCase):
    def test_both_import_orders(self):
        for first, second in (("deep_gemm", "deep_gemm_pod"), ("deep_gemm_pod", "deep_gemm")):
            with self.subTest(first=first):
                subprocess.run([sys.executable, __file__, first, second], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        check_order(sys.argv[1:])
    else:
        unittest.main()
