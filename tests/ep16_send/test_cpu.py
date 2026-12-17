import copy
import base64
import csv
import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import model
from run import trace_events


class WorkloadTest(unittest.TestCase):
    def test_bundled_wheel(self):
        vendor = Path(__file__).parent / "vendor/tilexr"
        provenance = json.loads((vendor / "provenance.json").read_text())
        wheel = vendor / provenance["wheel"]
        data = wheel.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), provenance["sha256"])
        self.assertEqual(len(data), provenance["bytes"])
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            metadata = z.read("tilexr-0.3.0.dist-info/WHEEL").decode()
            self.assertIn("Tag: cp312-cp312-linux_aarch64", metadata)
            self.assertFalse(any(n.endswith((".py", ".pyx", ".c", ".cpp", ".h", ".hpp"))
                                 for n in names))
            hosts = [n for n in names if n.endswith(".so")]
            self.assertEqual(len(hosts), 4)
            self.assertEqual(sum(n.endswith(".o") for n in names), 2)
            for name in hosts:
                elf = z.read(name)
                self.assertEqual(elf[:4], b"\x7fELF")
                self.assertEqual(struct.unpack_from("<H", elf, 18)[0], 183)
            records = z.read("tilexr-0.3.0.dist-info/RECORD").decode()
            for name, digest, size in csv.reader(io.StringIO(records)):
                if not digest:
                    continue
                blob = z.read(name)
                algorithm, value = digest.split("=", 1)
                self.assertEqual(algorithm, "sha256")
                observed = base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")
                self.assertEqual(observed, value)
                self.assertEqual(len(blob), int(size))

    def test_reference_route_and_bytes(self):
        model.validate_plan()
        for iteration in (0, 1):
            received = [bytearray(model.BUFFER_BYTES - model.SOURCE_BYTES) for _ in range(16)]
            for sender in range(16):
                sources = [model.payload(sender, token, iteration) for token in range(64)]
                for worker in range(16):
                    for peer, token, dest in model.routes(sender, worker):
                        offset = dest - model.SOURCE_BYTES
                        received[peer][offset:offset + model.ROW_BYTES] = sources[token]
            for rank, output in enumerate(received):
                self.assertEqual(bytes(output), model.expected(rank, iteration))
        self.assertNotEqual(model.payload(0, 0, 0), model.payload(0, 0, 1))
        self.assertNotEqual(model.payload(0, 0, 0), model.payload(0, 1, 0))

    def test_device_route_matches_python(self):
        # Compile the real kernel's shared Route, then compare every descriptor.
        root = Path(__file__).resolve().parents[2]
        source = r"""
#include <deep_gemm/ep16_send.hpp>
#include <iostream>
int main() {
    for (unsigned rank=0; rank<16; ++rank)
        for (unsigned worker=0; worker<16; ++worker) {
            deep_gemm::ep16_send::Route r(rank, worker);
            for (unsigned i=0; i<12; ++i)
                std::cout << r.peer << ' ' << r.src(i)/5120 << ' '
                          << r.dst+i*5120 << '\n';
        }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            cpp, exe = Path(tmp) / "route.cpp", Path(tmp) / "route"
            cpp.write_text(source)
            include_dirs = [root / "tests/ep16_send/native/deep_gemm/include",
                            root / "deep_gemm/include"]
            subprocess.run(["g++", "-std=c++17", *sum((["-I", str(path)] for path in include_dirs), []),
                            str(cpp), "-o", str(exe)], check=True)
            observed = [tuple(map(int, row.split())) for row in
                        subprocess.check_output([str(exe)], text=True).splitlines()]
        expected = [route for rank in range(16) for worker in range(16)
                    for route in model.routes(rank, worker)]
        self.assertEqual(observed, expected)

    def test_global_time_and_rejection(self):
        rows = [dict(rank=r, start=1000 + r * 10, end=2000 + r * 20, valid=True,
                     reference_cycle=500, release_cycle=500 + r,
                     error_bound_cycles=20, cycles_per_us=1000, event_us=1)
                for r in range(16)]
        result = model.aggregate(rows, 1000)
        self.assertEqual(result["global_us"], 1.3)
        self.assertAlmostEqual(result["gbps_per_rank"], 983040 / 1300)
        for mutation in (lambda x: x[0].update(valid=False),
                         lambda x: x[0].update(reference_cycle=501),
                         lambda x: x[0].update(end=1),
                         lambda x: x[0].update(rank=1)):
            broken = copy.deepcopy(rows)
            mutation(broken)
            with self.assertRaises(ValueError):
                model.aggregate(broken, 1000)

    def test_trace_all_cases(self):
        for mode, count in model.CASES.items():
            ticks = []
            for worker in range(16):
                n = 11 if worker < count else 10
                ticks.append([100, 1000, *range(101, 101 + n), *([0] * (62 - n))])
            events = trace_events(ticks, 0, mode,
                                  dict(offset_cycles=10, reference_cycle=50))
            for worker in range(16):
                lane = [e for e in events if e["tid"] == 1000 + worker]
                self.assertAlmostEqual(sum(e["dur"] for e in lane), .9)
                self.assertEqual(lane[-1]["name"], "CQ_WAIT" if worker < count else "MTE3_DRAIN")
            ticks[0][2] = 0
            with self.assertRaises(ValueError):
                trace_events(ticks, 0, mode, dict(offset_cycles=0, reference_cycle=0))

    def test_perfetto_thread_ids_are_unique_nonzero_and_separate_from_pids(self):
        ticks = [[100, 1000, *range(101, 111), *([0] * 52)] for _ in range(16)]
        tracks = set()
        for rank in range(16):
            events = trace_events(ticks, rank, "mem",
                                 dict(offset_cycles=0, reference_cycle=0))
            for worker in range(16):
                lane = [e for e in events if e["args"]["worker"] == worker]
                self.assertEqual(sum(e["name"] == "INIT" for e in lane), 1)
                self.assertEqual({e["tid"] for e in lane}, {1000 + rank * 16 + worker})
            tracks.update(e["tid"] for e in events)
        self.assertEqual(len(tracks), 256)
        self.assertTrue(tracks.isdisjoint(range(16)))

    def test_tilexr_uses_business_stream_and_rejects_missed_deadline(self):
        from alignment import TileXRAlign
        stream = SimpleNamespace(synchronize=lambda: None)
        torch = SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: stream),
                                tensor=lambda *a, **kw: SimpleNamespace(item=lambda: 1), int64=0)
        dist = SimpleNamespace(all_reduce=lambda *a, **kw: None)
        torch.distributed = dist
        selected_streams = []
        missed = [True]
        def sleep(target, stream):
            selected_streams.append(stream)
            return SimpleNamespace(read=lambda:
                SimpleNamespace(missed_deadline=missed[0], reference_release_cycle=1001))
        session = SimpleNamespace(
            synchronize=lambda: SimpleNamespace(local=SimpleNamespace(offset_cycles=7, error_bound_cycles=2),
                                                 cycles_per_second=10**9, generation=1, parent_ranks=(0,), edge_transports=("memory",)),
            deadline_after=lambda _: 1000,
            sleep_at=sleep)
        adapter = TileXRAlign.__new__(TileXRAlign)
        adapter.session, adapter.group, adapter.lead_us = session, None, 200000
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}):
            with self.assertRaisesRegex(RuntimeError, "missed TileXR deadline"):
                with adapter.launch("test") as (info, before):
                    before()
                    self.assertEqual(info["offset_cycles"], 7)
                    self.assertEqual(info["cycles_per_us"], 1000)
            self.assertIs(selected_streams[0], stream)
            missed[0] = False
            torch.tensor = lambda *a, **kw: SimpleNamespace(item=lambda: 0)
            with adapter.launch("accepted") as (info, before):
                before()
            self.assertEqual(info["release_cycle"], 1001)


if __name__ == "__main__":
    unittest.main()
