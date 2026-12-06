"""CPU checks for the EP64 Combine URMA audit and profiler sample selection."""

from argparse import Namespace
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import run_dispatch_pair_ep64 as runner


class TestDispatchPairRun(unittest.TestCase):
    def test_independent_runs_with_the_same_basename_have_separate_node_directories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            scratch = root / "scratch"
            paths = []
            with patch.dict(sys.modules, fcntl=Mock(LOCK_EX=2, LOCK_NB=4)), patch.object(
                    runner, "stage", side_effect=RuntimeError("stop before NPU setup")):
                for job in ("first", "second"):
                    run = root / job / "run"
                    (run / "control").mkdir(parents=True)
                    script = run / runner.FILES[0]
                    script.touch()
                    runner.save(run / "manifest.json", {"files": {script.name: runner.sha(script)}})
                    args = Namespace(run=run, local_root=scratch, node=7, python=Path(sys.executable))
                    with patch.object(runner, "__file__", str(script)):
                        with self.assertRaisesRegex(RuntimeError, "stop before NPU setup"):
                            runner.node(args)
                        with self.assertRaises(FileExistsError):
                            runner.node(args)
                    paths.append(Path(runner.read(run / "control" / "abort_7.json")["local"]))
            self.assertNotEqual(*paths)
            self.assertTrue(all(path.is_dir() for path in paths))

    def test_requested_matrix(self):
        self.assertEqual(runner.case_matrix({}), ((1024, "balanced"),))
        self.assertEqual(runner.case_matrix({"all_batch_sizes": True}),
                         tuple((bs, "balanced") for bs in (8, 16, 32, 64, 128, 256, 512, 1024)))

    def test_union_modes_share_wheel_and_seal_distinct_configs(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            hosts = root / "hosts.txt"
            hosts.write_text("".join(f"192.0.2.{host}\n" for host in range(1, 9)))
            ports = [42, 51, 73, 82, 16, 24, 5, 11]
            wheel = root / "candidate.whl"
            with patch.object(runner, "checked_wheel", return_value={"wheel_sha": "shared"}) as check:
                for i, sync in enumerate(("v2", "v3", "v4", "v5")):
                    args = Namespace(run=root / sync, wheel=wheel, hosts=hosts, port=29930 + i,
                                     timeout=60, union_sync=sync, union_port_order=ports, all_batch_sizes=True)
                    runner.prepare(args)
                    manifest = runner.read(args.run / "manifest.json")
                    self.assertTrue(manifest["all_batch_sizes"])
                    self.assertEqual(manifest["wheel"], str(wheel.resolve()))
                    self.assertEqual(manifest["wheel_sha"], "shared")
                    self.assertEqual(manifest["union_sync"], sync)
                    self.assertEqual(manifest["union_port_ids"], [p for p in ports for _ in range(8)])
                self.assertEqual(check.call_count, 4)

    def test_union_mode_requires_physical_port_order(self):
        self.assertEqual(runner.union_options(None, None), {})
        for sync, ports in (("v2", None), (None, list(range(8))), ("v3", [1] * 8)):
            with self.subTest(sync=sync, ports=ports), self.assertRaisesRegex(RuntimeError, "eight distinct"):
                runner.union_options(sync, ports)

    def test_duration_filters_and_sorts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_details.csv"
            with path.open("w", newline="") as stream:
                out = csv.writer(stream)
                out.writerow(("Name", "Task Start Time(us)", "Task Duration(us)"))
                out.writerow(("HcclAllReduce", -1, 999))
                out.writerows(("mega_moe_impl", i, i + 1) for i in reversed(range(20)))
            self.assertEqual(runner.durations(path.parent), list(range(1, 21)))
            with path.open("a") as stream:
                stream.write("mega_moe_impl,0,1\n")
            with self.assertRaisesRegex(RuntimeError, "unique"):
                runner.durations(path.parent)

    def test_full_archive_required_and_reports_only_observed_pairs(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            manifest = {"commit": "candidate", "wheel_sha": "fixture", "all_batch_sizes": True}
            runner.save(root / "manifest.json", manifest)
            for bs, routing in runner.case_matrix(manifest):
                for rank in range(64):
                    case = root / "nodes" / f"node_{rank // 8}" / runner.case_name(bs, routing)
                    case.mkdir(parents=True, exist_ok=True)
                    prefix = case / f"rank{rank:04d}"
                    runner.save(Path(f"{prefix}_perf.json"), dict(rank=rank, bs=bs, routing=routing,
                        commit="candidate", backend="urma", timer=False, trace_round=35, trace_lead_in=4,
                        warmup_output_matches_timer=True,
                        duration_us=[999] * 10 + [100 + rank] * 10, trace_events=97))
                    validation = Path(f"{prefix}_validation.json")
                    remote_rows = bs * 6 * 7 // 8
                    per_core, remainder = divmod(remote_rows, 32)
                    runner.save(validation, dict(rank=rank, bf16_equal=True,
                        mte_expert_counts=[bs] * 6, expert_counts=[bs] * 6,
                        ctp_rows=[per_core + (core < remainder) for core in range(32)],
                        expected_ctp_rows=remote_rows, ctp_bytes=remote_rows * runner.ROW_BYTES))
                    rows = 2 if rank == 1 else 1
                    runner.save(Path(f"{prefix}_timer.json"), dict(metadata={"timer_protocol": 4},
                        traceEvents=[{"ph": "X", "name": "KERNEL_TIMING", "pid": rank}] * 96 +
                        [{"ph": "X", "name": "AIV_DISPATCH_ISSUE_0", "pid": rank,
                          "args": {"dispatch_rows": rows}}]))
                    trace_csv = Path(f"{prefix}_timer.csv")
                    trace_csv.write_text("family,dispatch_rows\n" + "KERNEL_TIMING,\n" * 96 +
                                         f"AIV_DISPATCH_ISSUE,{rows}\n")
            result = runner.audit(root)
            self.assertEqual(list(result), [runner.case_name(*case) for case in runner.case_matrix(manifest)])
            self.assertEqual(result["bs1024_balanced"]["rank_max_mean_us"], 163)
            self.assertEqual(result["bs1024_balanced"]["tagged_dispatch_pairs"], 1)
            self.assertEqual(result["bs1024_balanced"]["ctp_rows"], 344064)
            receipt = runner.read(validation)
            receipt["ctp_rows"][0] -= 1
            validation.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(RuntimeError, "Invalid CTP receipt"):
                runner.audit(root)
            receipt["ctp_rows"][0] += 1
            validation.write_text(json.dumps(receipt))
            trace_csv.unlink()
            with self.assertRaises(FileNotFoundError):
                runner.audit(root)


if __name__ == "__main__":
    unittest.main()
