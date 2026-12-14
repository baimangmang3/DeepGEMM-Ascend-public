from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cases import Case
from checkpoint import VERSION, append_result, case_key, completed_cases, source_signature
from run import CaseValidationError, execute_cases, parser


def result(case, signature='source-A', status='passed', warmup=1, samples=1):
    return dict(case=asdict(case), status=status, warmup=warmup, samples=samples,
                rank_us=[[1.0] * samples for _ in range(case.world)],
                checkpoint=dict(version=VERSION, key=case_key(case, warmup, samples, signature), code=signature))


class RootDist:
    group = SimpleNamespace(WORLD='group')

    def get_rank(self):
        return 0

    def get_world_size(self):
        return 2

    def all_gather_object(self, output, value, group):
        output[:] = [value, value]

    def broadcast_object_list(self, value, src, group):
        pass


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / 'results.jsonl'
        self.case = Case(suite='probe', world=2, local_world=2, plane='fullmesh_only',
                         hidden=512, builder='simt', pack=4)

    def test_passed_identity_includes_every_parameter_rounds_and_source(self):
        append_result(self.output, result(self.case))
        done = completed_cases(self.output, 'source-A')
        self.assertEqual(done, {case_key(self.case, 1, 1, 'source-A')})
        for candidate in (replace(self.case, direction='read'), replace(self.case, sge_layout='contiguous'),
                          replace(self.case, jetties='8_4'), replace(self.case, hidden=1024)):
            self.assertNotIn(case_key(candidate, 1, 1, 'source-A'), done)
        self.assertNotIn(case_key(self.case, 2, 1, 'source-A'), done)
        self.assertNotIn(case_key(self.case, 1, 2, 'source-A'), done)
        self.assertEqual(completed_cases(self.output, 'source-B'), set())

    def test_failed_unsupported_legacy_and_incomplete_results_are_not_passes(self):
        for status in ('failed', 'unsupported', 'running'):
            append_result(self.output, result(self.case, status=status))
        legacy = result(self.case)
        del legacy['checkpoint']
        append_result(self.output, legacy)
        incomplete = result(self.case)
        incomplete['rank_us'] = [[1.0]]
        append_result(self.output, incomplete)
        self.assertEqual(completed_cases(self.output, 'source-A'), set())

    def test_later_failure_is_retried_and_success_can_finish_it(self):
        append_result(self.output, result(self.case))
        append_result(self.output, result(self.case, status='failed'))
        self.assertEqual(completed_cases(self.output, 'source-A'), set())
        append_result(self.output, result(self.case))
        self.assertEqual(len(completed_cases(self.output, 'source-A')), 1)

    def test_interrupted_tail_is_preserved_and_next_append_is_valid(self):
        append_result(self.output, result(self.case))
        tail = b'{"case": "interrupted-\xe4'
        with self.output.open('ab') as stream:
            stream.write(tail)
        with self.assertWarnsRegex(UserWarning, 'interrupted final record'):
            done = completed_cases(self.output, 'source-A')
        self.assertEqual(len(done), 1)
        backups = list(self.output.parent.glob(self.output.name + '.partial-*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), tail)
        append_result(self.output, result(replace(self.case, probe='wrap')))
        self.assertEqual(len(completed_cases(self.output, 'source-A')), 2)
        self.assertEqual(len([json.loads(s) for s in self.output.read_text().splitlines()]), 2)

    def test_complete_last_record_without_newline_is_kept(self):
        self.output.write_text(json.dumps(result(self.case)), encoding='utf-8')
        self.assertEqual(len(completed_cases(self.output, 'source-A')), 1)
        append_result(self.output, result(self.case))
        self.assertEqual(len(self.output.read_text().splitlines()), 2)

    def test_corrupt_middle_line_fails_without_discarding_data(self):
        raw = b'not-json\n' + json.dumps(result(self.case)).encode() + b'\n'
        self.output.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'invalid JSONL record'):
            completed_cases(self.output, 'source-A')
        self.assertEqual(self.output.read_bytes(), raw)

    def test_nonfinite_or_unmatched_receipts_do_not_skip(self):
        for t in (float('nan'), float('inf'), 0, -1):
            row = result(self.case)
            row['rank_us'][0][0] = t
            self.output.write_text(json.dumps(row) + '\n', encoding='utf-8')
            self.assertEqual(completed_cases(self.output, 'source-A'), set())
        row = result(self.case)
        row['checkpoint']['key'] = 'wrong'
        self.output.write_text(json.dumps(row) + '\n', encoding='utf-8')
        self.assertEqual(completed_cases(self.output, 'source-A'), set())

    def test_source_digest_ignores_docs_and_normalizes_checkout_line_endings(self):
        root = Path(self.directory.name) / 'repo/tests/comm_scenarios'
        for name in ('run.py', 'cases.py', 'build.py', 'clock_align.py', 'checkpoint.py', 'native/extension.cpp'):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'source\n')
        header = root.parents[1] / 'deep_gemm/include/base.hpp'
        header.parent.mkdir(parents=True)
        header.write_bytes(b'header\n')
        first = source_signature(root)
        (root / 'README.md').write_text('documentation')
        (root / 'run.py').write_bytes(b'source\r\n')
        self.assertEqual(source_signature(root), first)
        header.write_bytes(b'changed\n')
        self.assertNotEqual(source_signature(root), first)

    def test_batch_failure_then_resume_skips_success_and_finishes_remaining(self):
        cases = [self.case, replace(self.case, probe='wrap')]
        args = SimpleNamespace(matrix=False, warmup=1, samples=1, output=self.output, resume=True)
        attempted = []

        def fail_second(c, args, group):
            attempted.append(c)
            if c == cases[1]:
                raise RuntimeError('injected failure')
            return result(c)

        with patch('run.source_signature', return_value='source-A'), patch('run.run_case', side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, 'injected failure'):
                execute_cases(cases, args, RootDist())
        self.assertEqual(attempted, cases)
        self.assertEqual(len(completed_cases(self.output, 'source-A')), 1)
        attempted.clear()

        def succeed(c, args, group):
            attempted.append(c)
            return result(c)

        with patch('run.source_signature', return_value='source-A'), patch('run.run_case', side_effect=succeed):
            execute_cases(cases, args, RootDist())
            execute_cases(cases, args, RootDist())
        self.assertEqual(attempted, cases[1:])
        self.assertEqual(len(completed_cases(self.output, 'source-A')), 2)

    def test_different_rank_inputs_fail_before_execution(self):
        dist = RootDist()
        dist.all_gather_object = lambda out, value, group: out.__setitem__(slice(None), [value, 'different'])
        args = SimpleNamespace(matrix=False, warmup=1, samples=1, output=self.output, resume=True)
        with patch('run.run_case') as execute:
            with self.assertRaisesRegex(ValueError, 'all ranks'):
                execute_cases([self.case], args, dist)
            execute.assert_not_called()

    def test_resume_retries_validation_failure_after_matrix_kept_running(self):
        cases = [self.case, replace(self.case, probe='wrap'), replace(self.case, pack=3)]
        args = SimpleNamespace(matrix=True, warmup=1, samples=1, output=self.output, resume=True)
        attempted = []

        def validate(c, args, group):
            attempted.append(c)
            if c == cases[1]:
                raise CaseValidationError('synchronized validation failure')
            return result(c)

        with patch('run.source_signature', return_value='source-A'), patch('run.run_case', side_effect=validate):
            counts = execute_cases(cases, args, RootDist())
        self.assertEqual(counts, dict(passed=2, failed=1, unsupported=0))
        self.assertEqual(attempted, cases)
        with patch('run.source_signature', return_value='source-A'), patch('run.run_case', return_value=result(cases[1])) as execute:
            counts = execute_cases(cases, args, RootDist())
        execute.assert_called_once_with(cases[1], args, RootDist.group.WORLD)
        self.assertEqual(counts, dict(passed=1, failed=0, unsupported=0))
        self.assertEqual(len(completed_cases(self.output, 'source-A')), 3)

    def test_root_output_errors_are_broadcast_before_next_case(self):
        args = SimpleNamespace(matrix=False, warmup=1, samples=1, output=self.output, resume=True)
        with patch('run.run_case', return_value=result(self.case)), patch('run.append_result', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(RuntimeError, 'cannot write checkpoint.*disk full'):
                execute_cases([self.case], args, RootDist())

    def test_worker_uses_root_plan_without_opening_its_local_output(self):
        cases = [self.case, replace(self.case, probe='wrap')]
        args = SimpleNamespace(matrix=False, warmup=1, samples=1, output=self.output, resume=True)
        dist = RootDist()
        dist.get_rank = lambda: 1
        replies = iter([dict(pending=[1], error=None), None])
        dist.broadcast_object_list = lambda value, src, group: value.__setitem__(0, next(replies))
        with patch('run.completed_cases', side_effect=AssertionError('worker opened local checkpoint')), \
                patch('run.append_result', side_effect=AssertionError('worker wrote checkpoint')), \
                patch('run.run_case', return_value=result(cases[1])) as execute:
            execute_cases(cases, args, dist)
            execute.assert_called_once_with(cases[1], args, dist.group.WORLD)

    def test_non_resume_run_still_executes_previously_passed_case(self):
        append_result(self.output, result(self.case))
        args = SimpleNamespace(matrix=False, warmup=1, samples=1, output=self.output, resume=False)
        with patch('run.source_signature', return_value='source-A'), patch('run.run_case', return_value=result(self.case)) as execute:
            execute_cases([self.case], args, RootDist())
            execute.assert_called_once()
        self.assertEqual(len(self.output.read_text().splitlines()), 2)

    def test_read_error_stops_before_any_case(self):
        self.output.write_text('invalid record\n', encoding='utf-8')
        args = SimpleNamespace(matrix=False, warmup=1, samples=1, output=self.output, resume=True)
        with patch('run.run_case') as execute:
            with self.assertRaisesRegex(RuntimeError, 'cannot read checkpoint.*invalid JSONL'):
                execute_cases([self.case], args, RootDist())
            execute.assert_not_called()

    def test_resume_flag_is_opt_in(self):
        self.assertFalse(parser().parse_args(['--run']).resume)
        self.assertTrue(parser().parse_args(['--run', '--matrix', '--resume']).resume)


if __name__ == '__main__':
    unittest.main()
