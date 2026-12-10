"""Check the host-only ABBA report, including iteration-wise slowest-rank sampling."""
import contextlib
import io
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch


class TransportReportTests(unittest.TestCase):
    def test_format_ab_requires_same_routing_correct_width_and_parity(self):
        script = Path(__file__).resolve().parents[1] / 'run_ep64_fp8_combine.sh'
        worker, report = re.findall("<<'PY'\n(.*?)\nPY\n", script.read_text(encoding='utf8'), re.S)
        compile(worker, 'worker', 'exec')
        runner = ModuleType('run_megamoe_ep64')
        runner.verify = lambda *args: None
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, run_megamoe_ep64=runner):
            root = Path(tmp)
            for mode in ('bf16_a', 'mxfp8_a', 'mxfp8_b', 'bf16_b'):
                phase = root / mode
                phase.mkdir()
                mx = mode.startswith('mxfp8')
                (phase / 'rank_max_percentiles.csv').write_text('tokens_per_rank,p50_us,p95_us\n512,100,100\n')
                log = (f'BS512 combine backend=v5\nBS512 format={mode.split("_")[0]} backend=v5 '
                       f'wire={5280 if mx else 10240} URMA_width={4096 if mx else 10240} '
                       f'URMA_rows=1200 gmm2_quant={int(mx)} cache_scales={int(mx)}\n')
                if mode == 'mxfp8_a':
                    log += 'BS512 MX parity verified; BF16 max_token_normalized_squared_error=0.0005\n'
                (phase / 'node0_fixture.log').write_text(log)
                for rank in range(64):
                    case = phase / f'node{rank//8:02d}/case001_bs512_shared1'
                    case.mkdir(parents=True, exist_ok=True)
                    # The slow rank changes across iterations. A median over ranks is wrong here.
                    (case / f'rank{rank:04d}_msprof.csv').write_text('iteration,duration_us\n' + ''.join(
                        f'{i},{(80 if mx else 100) + 4 * (rank == i)}\n' for i in range(1, 31)))
            report = compile(report, 'report', 'exec')
            out = io.StringIO()
            with patch.object(sys, 'argv', ['report', tmp, '0', '512']), contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit) as done:
                    exec(report, {})
                self.assertEqual(done.exception.code, 0)
                self.assertIn('BF16 P50/P95=104.000/104.000 us; MXFP8 P50/P95=84.000/84.000 us', out.getvalue())
                self.assertIn('P50 speedup=1.2381x', out.getvalue())
                for mode, original, invalid, message in (
                    ('bf16_b', 'URMA_width=10240', 'URMA_width=4096', 'Invalid measured width'),
                    ('mxfp8_b', 'URMA_rows=1200', 'URMA_rows=1100', 'Inconsistent routing'),
                    ('mxfp8_b', 'cache_scales=1', 'cache_scales=0', 'Inconsistent routing'),
                    ('mxfp8_a', 'error=0.0005', 'error=nan', 'Missing finite'),
                ):
                    path = root / mode / 'node0_fixture.log'
                    content = path.read_text()
                    path.write_text(content.replace(original, invalid))
                    with self.subTest(mode=mode, invalid=invalid), self.assertRaisesRegex(ValueError, message):
                        exec(report, {})
                    path.write_text(content)

    def test_abba_wire_accounting_and_percentiles(self):
        script = Path(__file__).resolve().parents[1] / 'run_ep64_fp8_combine.sh'
        worker, report = re.findall("<<'PY'\n(.*?)\nPY\n", script.read_text(encoding='utf8'), re.S)
        compile(worker, 'worker', 'exec')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ('urma_a', 'split_a', 'split_b', 'urma_b'):
                folder = root / mode
                folder.mkdir()
                (folder / 'rank_max_percentiles.csv').write_text('tokens_per_rank,p50_us,p95_us\n256,100,100\n')
                for rank in range(64):
                    case = folder / f'node{rank//8:02d}/case001_bs256_shared1'
                    case.mkdir(parents=True, exist_ok=True)
                    times = [100 + (5 if mode.startswith('urma') else 0) + int(rank == i%64) for i in range(1,31)]
                    (case / f'rank{rank:04d}_msprof.csv').write_text(
                        'iteration,duration_us\n' + ''.join(f'{i},{v}\n' for i,v in enumerate(times,1)))
            log = root/'urma_a/node0_fixture.log'
            log.write_text('BS256 combine backend=v0\n'
                           'BS256 split=0 staged=1 verified rows=10 URMA_payload=52800 peer_MTE_tail=0\n'
                           'BS256 split=1 staged=1 verified rows=10 URMA_payload=40960 peer_MTE_tail=11840\n')
            runner = ModuleType('run_megamoe_ep64')
            runner.verify = lambda *args: None
            with patch.dict(sys.modules, run_megamoe_ep64=runner), patch.object(sys, 'argv', ['report', tmp, '0', '256']):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as done:
                    exec(compile(report, 'report', 'exec'), {})
                self.assertEqual(done.exception.code,0)
                self.assertIn('pure P50/P95=106.000/106.000; split=101.000/101.000',out.getvalue())
                self.assertIn('split-minus-pure=-5.000',out.getvalue())
                self.assertIn('lower observed P50: split', out.getvalue())
                log.write_text(log.read_text().replace('11840','1184'))
                with contextlib.redirect_stdout(out), self.assertRaisesRegex(ValueError,'Missing verified'):
                    exec(compile(report,'report','exec'), {})


    def test_quant_ab_reports_measured_transport(self):
        script = Path(__file__).resolve().parents[1] / 'run_ep64_fp8_combine.sh'
        _, report = re.findall("<<'PY'\n(.*?)\nPY\n", script.read_text(encoding='utf8'), re.S)
        runner = ModuleType('run_megamoe_ep64')
        runner.verify = lambda *args: None
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, run_megamoe_ep64=runner):
            root = Path(tmp)
            for mode in ('grouped', 'staged'):
                (root/mode).mkdir()
                (root/mode/'rank_max_percentiles.csv').write_text('tokens_per_rank,p50_us,p95_us\n256,100,100\n')
            checks = ''.join(f'BS256 staged={st} urma={u} matches grouped MTE on 64 ranks; URMA WRITEs={n}\n'
                             for st in (0, 1) for u,n in [(False, 0), (True, 10)])
            for head, tail in [(4096, 1184), (5280, 0)]:
                (root/'grouped/node0_fixture.log').write_text(
                    f'BS256 combine backend=v0\nBS256 measured MXFP8: URMA={head} B MTE_tail={tail} B per remote row\n'+checks)
                out = io.StringIO()
                with patch.object(sys, 'argv', ['report', tmp, '0', '256']), contextlib.redirect_stdout(out):
                    exec(compile(report, 'report', 'exec'), {})
                self.assertIn(f'URMA_payload={10*head} B, peer_MTE_tail={10*tail} B', out.getvalue())
