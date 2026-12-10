"""Packaging contract tests; no torch/CANN/device required."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('operator_builder', ROOT / 'scripts/build_operator_wheels.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class OperatorPackagingTest(unittest.TestCase):
    def test_independent_payloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            payloads = []
            for component in builder.COMPONENTS:
                destination = Path(temporary) / component
                package = builder.stage(component, destination)
                package_dir = destination / package
                self.assertFalse((destination / 'deep_gemm').exists())
                payloads.append({str(p.relative_to(destination)) for p in package_dir.rglob('*') if p.is_file()})
                initializer = (package_dir / '__init__.py').read_text()
                compile(initializer, str(package_dir / '__init__.py'), 'exec')
                self.assertNotIn('import deep_gemm', initializer)
                self.assertIn(package + ':', initializer)
                entry = (destination / 'csrc/operator_python_api.cpp').read_text()
                self.assertIn(f'apis/{component}.hpp', entry)
                other = 'mega_moe' if component == 'mega_mhc' else 'mega_mhc'
                self.assertNotIn(f'apis/{other}.hpp', entry)
                self.assertTrue((package_dir / 'include/deep_gemm' / f'{component}.hpp').is_file())
                self.assertEqual((package_dir / 'mega').exists(), component == 'mega_moe')
                setup = (destination / 'setup.py').read_text()
                compile(setup, str(destination / 'setup.py'), 'exec')
                self.assertIn("('deep_gemm', PACKAGE + '_host')", setup)
                self.assertNotIn("'tilelang'", setup)
                if component == 'mega_moe':
                    # Keep wrappers/signatures exactly in sync with the complete package.
                    self.assertEqual((package_dir / 'mega/inference.py').read_bytes(),
                                     (ROOT / 'deep_gemm/mega/inference.py').read_bytes())
            self.assertFalse(payloads[0] & payloads[1])

    def test_invalid_component_does_not_create_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'bad'
            with self.assertRaises(ValueError):
                builder.stage('all', destination)
            self.assertFalse(destination.exists())

    def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / 'keep'
            marker.write_text('unchanged')
            with self.assertRaises(FileExistsError):
                builder.stage('mega_mhc', temporary)
            self.assertEqual(marker.read_text(), 'unchanged')


if __name__ == '__main__':
    unittest.main()
