"""Matrix failure policy, with the unavailable NPU boundary replaced by a stub."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from cases import Case
import run


class MatrixFailureTest(unittest.TestCase):
    def invoke(self, cases, execute, matrix=True):
        dist = types.ModuleType('torch.distributed')
        dist.group = types.SimpleNamespace(WORLD=object())
        dist.get_rank = lambda: 0
        dist.get_world_size = lambda: 64
        dist.all_gather_object = lambda values, value, group: values.__setitem__(slice(None), [value] * 64)
        dist.broadcast_object_list = lambda values, src, group: None
        dist.init_process_group = Mock()
        dist.destroy_process_group = Mock()
        torch = types.ModuleType('torch')
        torch.distributed = dist
        torch.npu = types.SimpleNamespace(set_device=Mock())
        modules = {'torch': torch, 'torch.distributed': dist, 'torch_npu': types.ModuleType('torch_npu')}
        raised, output = None, io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / 'results.jsonl'
            argv = ['run.py', '--run', '--output', str(result)] + (['--matrix'] if matrix else [])
            with patch.dict(sys.modules, modules), patch.dict(os.environ, LOCAL_RANK='0', LOCAL_WORLD_SIZE='8', RANK='0'), \
                    patch.object(sys, 'argv', argv), patch.object(run, 'selected', return_value=iter(cases)), \
                    patch.object(run, 'run_case', side_effect=execute) as worker, redirect_stdout(output):
                try:
                    run.main()
                except (RuntimeError, SystemExit) as error:
                    raised = error
            records = [json.loads(line) for line in result.read_text().splitlines()] if result.exists() else []
        return records, raised, output.getvalue(), worker.call_count, dist

    def test_validation_failure_is_recorded_and_later_case_runs(self):
        cases = [Case(bs=32), Case(bs=64), Case(bs=128)]

        def execute(case, *_):
            if case.bs == 64:
                raise run.CaseValidationError('global validation failed')
            return dict(case=asdict(case), status='passed')

        records, raised, output, count, dist = self.invoke(cases, execute)
        self.assertEqual(count, 3)
        self.assertEqual([r['status'] for r in records], ['passed', 'failed', 'passed'])
        self.assertEqual(records[1]['case'], asdict(cases[1]))
        self.assertIn('global validation failed', records[1]['error'])
        self.assertIsInstance(raised, SystemExit)
        self.assertEqual(raised.code, 1)
        summary = json.loads(output.split('COMM_MATRIX_SUMMARY ')[1])
        self.assertEqual(summary, dict(passed=2, failed=1, unsupported=0))
        dist.destroy_process_group.assert_called_once()

    def test_single_case_still_raises_validation_failure(self):
        def execute(*_):
            raise run.CaseValidationError('bad payload')

        records, raised, _, count, dist = self.invoke([Case()], execute, matrix=False)
        self.assertIsInstance(raised, run.CaseValidationError)
        self.assertEqual(records, [])
        self.assertEqual(count, 1)
        dist.destroy_process_group.assert_called_once()

    def test_unexpected_runtime_failure_is_not_silently_skipped(self):
        def execute(*_):
            raise RuntimeError('device or communication failure')

        records, raised, _, count, dist = self.invoke([Case(), replace(Case(), bs=32)], execute)
        self.assertIsInstance(raised, RuntimeError)
        self.assertNotIsInstance(raised, run.CaseValidationError)
        self.assertEqual(records, [])
        self.assertEqual(count, 1)
        dist.destroy_process_group.assert_called_once()


if __name__ == '__main__':
    unittest.main()
