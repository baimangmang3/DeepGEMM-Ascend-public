import unittest
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from cases import COMMIT, COPY, DRAIN, WAIT, JETTIES, Case, jetty_counts, matrix, placement, plans
from run import parser, selected
from build import MODULE_NAME, TEST_ROOT, build_spec
from clock_align import estimate_offset


class WorkloadTest(unittest.TestCase):
    def test_original_uniform_routes(self):
        c = Case(bs=32)
        actual = placement(c)
        # Independent source-style oracle: fill global expert buckets first.
        buckets = [[] for _ in range(384)]
        for route in range(64 * c.bs * 6):
            expert = (route % 64) * 6 + (route // 64) % 6
            buckets[expert].append(route)
        expected = {}
        stride = (c.bs // 64 + 1) | 1
        for expert, bucket in enumerate(buckets):
            sender = expert // 6
            for m in range(c.bs):
                route = bucket[m * stride % c.bs]
                peer = route // (c.bs * 6)
                if peer != sender:
                    expected.setdefault((sender, peer), []).append((expert % 6, route))
        self.assertEqual(dict(actual), expected)

    def check_transfer(self, c):
        table = plans(c)
        received = [[-1] * len(p['receive_ids']) for p in table]
        seen = set()
        for rank, plan in enumerate(table):
            for opcode, peer, local, remote, size, sges in plan['operations']:
                if opcode != COPY:
                    continue
                self.assertLessEqual(size, c.pack * c.row_bytes)
                self.assertEqual(size % c.row_bytes, 0)
                if c.builder != 'single':
                    self.assertEqual(abs(sges), size // c.row_bytes)
                    self.assertEqual(sges > 0, c.sge_stride == 2)
                else:
                    self.assertEqual(sges, 0)
                sender, receiver = (rank, peer) if c.direction == 'write' else (peer, rank)
                src, dst = (local, remote) if c.direction == 'write' else (remote, local)
                src //= c.row_bytes
                dst = dst // c.row_bytes - plan['source_rows']
                for offset in range(size // c.row_bytes):
                    src_row = src + offset * (2 if sges > 0 and c.direction == 'write' else 1)
                    dst_row = dst + offset * (2 if sges > 0 and c.direction == 'read' else 1)
                    key = receiver, dst_row
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    received[receiver][dst_row] = table[sender]['source_ids'][src_row]
        for rank, plan in enumerate(table):
            self.assertEqual(received[rank], plan['receive_ids'])

    def test_write_read_preaggregation_and_pack_ownership(self):
        for c in (Case(bs=32, pack=3),
                  Case(world=8, bs=32, pack=4, plane='fullmesh_only', direction='read'),
                  Case(bs=32, pack=4, plane='clos_only', layout='pre_aggregated', scope='peer'),
                  Case(suite='paced', bs=256, hidden=512, pack=4, mode='group32p',
                       pause_us=10, wait_stages=1, jetties='16_8', scope='peer'),
                  Case(suite='paced', bs=256, hidden=512, pack=4, mode='group32p_nodrain',
                       pause_us=10, wait_stages=1, jetties='48_16', scope='peer', direction='read',
                       dtype='fp8_scale', builder='simt', sge_layout='discrete'),
                  Case(suite='probe', bs=32, hidden=512, pack=4, plane='clos_only', direction='read',
                       dtype='fp8_scale', builder='simd', probe='wrap', jetties='16_0'),
                  Case(suite='controls', bs=32, hidden=512, pack=3, plane='clos_only',
                       layout='pre_aggregated', builder='simd', sge_layout='discrete')):
            with self.subTest(case=c):
                self.check_transfer(c)

    def test_stage_merge_and_group_drain_boundaries(self):
        for mode in ('flat64p', 'group32p', 'group32p_nodrain'):
            c = Case(suite='paced', bs=256, pack=3, mode=mode, wait_stages=1, scope='peer')
            plan = plans(c)[0]
            for start, end in zip(plan['bounds'], plan['bounds'][1:]):
                ops = plan['operations'][start:end]
                self.assertEqual([op[5] for op in ops if op[0] == WAIT], list(range(6)))
                self.assertEqual(sum(op[0] == DRAIN for op in ops), 2 if mode == 'group32p' else 1)
                commits = [i for i, op in enumerate(ops) if op[0] == COMMIT]
                self.assertEqual(len(commits), 4 if mode == 'group32p' else 3)
                current_stage = -1
                for op in ops:
                    if op[0] == WAIT:
                        current_stage = op[5]
                    if op[0] == COPY and mode != 'flat64p':
                        self.assertEqual(op[1] // 32, int(current_stage >= 3))

    def test_paced_clos_batch_limits_wqes_per_doorbell(self):
        flags = ['--list', '--suite', 'paced', '--plane', 'clos_only', '--bs', '512',
                 '--direction', 'write', '--dtype', 'bf16', '--pack', '2', '--mode', 'group32p',
                 '--jetties', '24:8', '--pause-us', '10', '--wait-stages', '1']
        plans_by_batch = []
        peaks = []
        for batch in (4, 32):
            cases = list(selected(parser().parse_args(flags + ['--batch', str(batch)])))
            self.assertEqual(len(cases), 1)
            c = cases[0]
            self.assertEqual((c.plane, c.batch), ('clos_only', batch))
            plan = plans(c)[0]
            plans_by_batch.append([op for op in plan['operations'] if op[0] != COMMIT])
            submitted = []
            for start, end in zip(plan['bounds'], plan['bounds'][1:]):
                pending = 0
                for op in plan['operations'][start:end]:
                    if op[0] == COPY:
                        pending += 1
                    elif op[0] == COMMIT:
                        self.assertIn(pending, range(1, batch + 1))
                        submitted.append(pending)
                        pending = 0
                    elif op[0] == DRAIN:
                        self.assertEqual(pending, 0)
            peaks.append(max(submitted))
        self.assertEqual(plans_by_batch[0], plans_by_batch[1])
        self.assertEqual(peaks[0], 4)
        self.assertGreater(peaks[1], peaks[0])

    def test_sgl_read_write_and_gaps(self):
        for direction in ('read', 'write'):
            for builder in ('simt', 'simd'):
                for pack in range(1, 5):
                    c = Case(bs=32, direction=direction, builder=builder, pack=pack, jetties='16_8')
                    for layout in ('contiguous', 'discrete'):
                        with self.subTest(case=c, layout=layout):
                            self.check_transfer(replace(c, sge_layout=layout))
                    for probe in (('normal', 'wrap') if pack > 1 else ('normal',)):
                        self.check_transfer(replace(c, suite='probe', probe=probe, plane='clos_only'))

    def test_jetty_allocation_preserves_traffic(self):
        baseline = sum(len(rows) for rows in placement(Case(bs=32)).values())
        for allocation, (six, two) in JETTIES.items():
            c = Case(bs=32, jetties=allocation)
            self.check_transfer(c)
            count = 0
            used = set()
            for rank, plan in enumerate(plans(c)):
                self.assertEqual(len(plan['bounds']), six + two + 8)
                for owner, (start, end) in enumerate(zip(plan['bounds'], plan['bounds'][1:])):
                    for op, peer, _, _, size, _ in plan['operations'][start:end]:
                        if op != COPY:
                            continue
                        count += size // c.row_bytes
                        if peer // 8 == rank // 8:
                            self.assertGreaterEqual(owner, six + two)
                        else:
                            self.assertLess(owner, six + two)
                            used.add(owner)
            self.assertEqual(count, baseline)
            self.assertEqual(used, set(range(six + two)))

    def test_case_contracts_and_backend_constraints(self):
        self.assertIsNone(Case().backend_constraint())
        for c in (Case(direction='read'), Case(builder='simt'), Case(jetties='48_16'), Case(suite='probe', builder='simd')):
            self.assertIsNone(c.backend_constraint())
        self.assertEqual(len(list(matrix('grouped'))), 80)
        self.assertEqual(len(list(matrix('paced'))), 2256)
        self.assertEqual(len(list(matrix('bandwidth', 8))), 288)
        with self.assertRaisesRegex(ValueError, 'pre_aggregated requires clos_only'):
            Case(layout='pre_aggregated').validate()
        with self.assertRaises(ValueError):
            replace(Case(suite='paced'), bs=32, mode='group32p').validate()

    def test_read_preserves_original_expert_initiator(self):
        c = Case(bs=32, direction='read', builder='simt', pack=4)
        table = plans(c)
        for rank, plan in enumerate(table):
            # Independent source contract: localIds are the expert's receive
            # rows for READ; remoteIds on each token-origin rank are sources.
            expected_receive = [route for (expert, _), rows in sorted(placement(c).items())
                                if expert == rank for _, route in rows]
            expected_source = [route for (_, origin), rows in sorted(placement(c).items())
                               if origin == rank for _, route in rows]
            self.assertEqual(plan['receive_ids'], expected_receive)
            self.assertEqual(plan['source_ids'], expected_source)
            self.assertTrue(all(route % 64 == rank for route in plan['receive_ids']))
        self.check_transfer(c)

    def test_matrix_covers_source_controls_and_paced_selectors(self):
        for flags in (['--suite', 'paced', '--direction', 'read', '--pack', '4'],
                      ['--suite', 'controls', '--bs', '512', '--builder', 'simt']):
            cases = list(selected(parser().parse_args(['--list'] + flags)))
            self.assertTrue(cases)
            for c in cases:
                c.validate()
        controls = list(matrix('controls'))
        self.assertEqual({(c.bs, c.builder, c.batch) for c in controls},
                         {(bs, builder, batch) for bs in (256, 512, 1024)
                          for builder in ('single', 'simt', 'simd') for batch in (4, 8, 16, 32)})
        flags = ['--list', '--suite', 'paced', '--bs', '256', '--mode', 'group32p',
                 '--direction', 'read', '--pack', '4', '--builder', 'simt',
                 '--jetties', '8:4', '12:4', '--pause-us', '0', '13', '--wait-stages', '0', '1', '3']
        cases = list(selected(parser().parse_args(flags)))
        self.assertEqual({(c.jetties, c.pause_us, c.wait_stages) for c in cases},
                         {(jetty, pause, wait) for jetty in ('8_4', '12_4') for pause in (0, 13) for wait in (0, 1)})
        self.assertTrue(all(c.builder == 'simt' for c in cases))

    def test_small_probe_topologies_and_custom_allocations(self):
        for world, local_world, plane in ((2, 2, 'fullmesh_only'), (2, 1, 'clos_only'),
                                          (4, 2, 'clos_only'), (6, 3, 'fullmesh_only'), (16, 8, 'clos_only')):
            for direction in ('read', 'write'):
                for layout in ('contiguous', 'discrete'):
                    c = Case(suite='probe', world=world, local_world=local_world, plane=plane,
                             builder='simt', direction=direction, pack=4, sge_layout=layout)
                    with self.subTest(case=c):
                        self.check_transfer(c)
                        self.assertIsNone(c.backend_constraint())
                        for rank, p in enumerate(plans(c)):
                            for op, peer, *_ in p['operations']:
                                if op == COPY:
                                    self.assertEqual(rank // local_world == peer // local_world,
                                                     plane == 'fullmesh_only')
        for allocation in ('8:4', '12_4', '1:0'):
            c = Case(bs=32, jetties=allocation, direction='read')
            c.validate()
            self.assertEqual(c.owner_count, sum(jetty_counts(allocation)) + 7)
            self.check_transfer(c)
        with self.assertRaises(ValueError):
            Case(jetties='64:1').validate()
        with self.assertRaises(ValueError):
            Case(suite='probe', world=2, local_world=1, plane='fullmesh_only', builder='simt').validate()
        c = Case(suite='probe', world=6, local_world=3, plane='clos_only', builder='simt')
        self.check_transfer(c)
        self.assertIsNotNone(c.backend_constraint())

    def test_rotating_read_sources_exceed_working_set(self):
        c = Case(bs=32, direction='read', read_working_set_mib=128)
        table = plans(c)
        self.assertEqual(len({p['slot_bytes'] for p in table}), 1)
        self.assertEqual(len({p['slots'] for p in table}), 1)
        self.assertGreater(table[0]['read_source_bytes'], 128 << 20)
        self.check_transfer(c)
        # Check two different physical slots with an independent address map.
        for slot in (0, table[0]['slots'] - 1):
            for rank, p in enumerate(table):
                for op, peer, local, remote, size, sges in p['operations']:
                    if op != COPY:
                        continue
                    local += slot * p['slot_bytes']
                    remote += slot * p['slot_bytes']
                    self.assertLessEqual(local + size, p['region_bytes'])
                    self.assertLessEqual(remote + size, table[peer]['region_bytes'])
        with self.assertRaisesRegex(ValueError, 'READ working set'):
            replace(c, direction='write').validate()

    def test_cli_constructs_without_runtime_dependencies(self):
        runner = Path(__file__).with_name('run.py')
        # -S disables site-packages: listing and planning require only stdlib.
        command = [sys.executable, '-S', str(runner)]
        result = subprocess.run(command + ['--list', '--suite', 'probe', '--world', '2',
                                            '--local-world', '1', '--plane', 'clos_only'],
                                capture_output=True, text=True, check=True)
        cases = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(cases), 28)
        self.assertTrue(all(c['construction_only'] for c in cases))
        result = subprocess.run(command + ['--plan', '--suite', 'probe', '--world', '2',
                                            '--local-world', '1', '--direction', 'read', '--pack', '4'],
                                capture_output=True, text=True, check=True)
        result = json.loads(result.stdout)
        self.assertTrue(result['construction_only'])
        self.assertEqual(result['rank'], 0)
        self.assertEqual(result['plan']['receive_ids'][::2], [4, 5, 6, 7])

    def test_test_extension_build_is_isolated(self):
        spec = build_spec('/sdk', '/torch_npu')
        self.assertEqual(spec['name'], MODULE_NAME)
        self.assertNotEqual(spec['name'], 'deep_gemm._C')
        self.assertTrue(all(Path(p).is_relative_to(TEST_ROOT) for p in spec['sources']))
        self.assertTrue(Path(spec['build_directory']).is_relative_to(TEST_ROOT))
        self.assertIn('-fvisibility=hidden', spec['extra_cflags'])
        self.assertIn('-Wl,-Bsymbolic', spec['extra_ldflags'])

    def test_clock_offset_uses_lowest_valid_rtt(self):
        rows = [(100, 170, 180, 150)] * 63 + [(100, 160, 170, 130)]
        self.assertEqual(estimate_offset(rows), (50, 10))
        self.assertIsNone(estimate_offset([(0, 0, 0, 0)] * 64))


if __name__ == '__main__':
    unittest.main()
