"""CPU-only scenario construction ported from TileXR eb1b5c1c.

No torch, TileXR or device dependency: this module also powers --list/--plan.
Offsets and lengths in the operation model are bytes. Opcodes: COPY, COMMIT,
DRAIN, WAIT, PAD_WRAP. Tables describe intended work; this module launches none.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product

COPY, COMMIT, DRAIN, WAIT, PAD_WRAP = range(5)
JETTIES = {"48_16": (48, 16), "24_24": (24, 24), "16_16": (16, 16),
           "16_8": (16, 8), "8_8": (8, 8), "16_0": (16, 0)}
OWNERS = 32  # DeepGEMM kNumAICores, not TileXR's owner count.


def jetty_counts(value):
    """Decode named and user-specified six:two owner allocations for the plan."""
    if value == 'native':
        return 0, 0
    try:
        six, two = map(int, value.replace(':', '_').split('_'))
    except ValueError:
        raise ValueError('jetties must be native or SIX:TWO') from None
    if six <= 0 or two < 0 or six + two > 64:
        raise ValueError('jetties require SIX > 0, TWO >= 0 and total <= 64')
    return six, two


@dataclass(frozen=True)
class Case:
    suite: str = 'bandwidth'
    world: int = 64
    bs: int = 256
    hidden: int = 5120
    direction: str = 'write'
    dtype: str = 'bf16'
    plane: str = 'clos_fullmesh'
    mode: str = 'flat64p'
    pack: int = 1
    batch: int = 16
    pause_us: int = 0
    wait_stages: int = 0
    scope: str = 'expert_peer'
    layout: str = 'direct'
    builder: str = 'single'
    jetties: str = 'native'
    probe: str = 'normal'
    local_world: int = 8
    sge_layout: str = 'auto'
    read_working_set_mib: int = 0

    @property
    def row_bytes(self):
        return self.hidden + self.hidden // 32 if self.dtype == 'fp8_scale' else 2 * self.hidden

    @property
    def stages(self):
        return 6 * ((self.bs + 255) // 256)

    @property
    def owner_count(self):
        return OWNERS if self.jetties == 'native' else sum(jetty_counts(self.jetties)) + 7

    @property
    def sge_stride(self):
        discrete = self.sge_layout == 'discrete' or (self.sge_layout == 'auto' and self.suite == 'probe')
        return 2 if self.builder != 'single' and discrete else 1

    @property
    def scatter(self):
        return self.sge_stride == 2

    def backend_constraint(self):
        if self.suite == 'probe' and self.plane == 'clos_only' and self.local_world & (self.local_world - 1):
            return 'native CLOS channels require 1/2/4/8 ranks per host'
        return None

    def validate(self):
        jetty_counts(self.jetties)
        if self.sge_layout not in ('auto', 'contiguous', 'discrete'):
            raise ValueError('unknown SGE layout')
        if self.builder == 'single' and self.sge_layout == 'discrete':
            raise ValueError('discrete SGE layout requires simt or simd')
        if self.read_working_set_mib < 0 or (self.read_working_set_mib and self.direction != 'read'):
            raise ValueError('READ working set requires READ and a nonnegative size')
        if self.builder not in ('single', 'simt', 'simd') or self.direction not in ('read', 'write'):
            raise ValueError('unknown descriptor builder/direction')
        if self.suite == 'probe' and self.plane not in ('fullmesh_only', 'clos_only'):
            raise ValueError('probe requires fullmesh_only or clos_only')
        if self.suite == 'probe' and self.probe == 'wrap' and self.pack == 1:
            raise ValueError('wrap probe requires at least two SGEs')
        if self.suite == 'probe' and self.builder == 'single':
            raise ValueError('probe requires simt or simd SGE builder')
        if self.suite == 'probe':
            if not 1 <= self.local_world <= 8 or not 2 <= self.world <= 64 or self.world % self.local_world:
                raise ValueError('probe requires 2..64 ranks and 1..8 equal ranks per host')
            if self.plane == 'fullmesh_only' and self.local_world < 2:
                raise ValueError('FullMesh probe requires at least two ranks per host')
            if self.plane == 'clos_only' and self.world <= self.local_world:
                raise ValueError('CLOS probe requires at least two hosts')
        elif self.world not in (8, 64) or self.local_world != 8:
            raise ValueError('workloads require world 8/64 and eight ranks per host')
        if self.bs not in (32, 64, 128, 256, 512, 1024):
            raise ValueError('expected BS 32/64/128/256/512/1024')
        if not 512 <= self.hidden <= 10240 or self.hidden % 512:
            raise ValueError('hidden must be a multiple of 512 in [512, 10240]')
        if not 1 <= self.pack <= 4 or self.batch not in (4, 8, 16, 32):
            raise ValueError('pack must be 1..4 and batch 4/8/16/32')
        if self.layout == 'pre_aggregated' and self.plane != 'clos_only':
            raise ValueError('pre_aggregated requires clos_only')
        if self.suite != 'probe' and self.world == 8 and self.plane != 'fullmesh_only':
            raise ValueError('cross-host scenarios require 64 ranks')
        if self.mode != 'flat64p' and (self.world != 64 or (self.suite == 'paced' and self.bs < 256)):
            raise ValueError('grouped pacing requires 64 ranks and BS >= 256')
        limit = self.stages // 2 if self.mode == 'group32p' else self.stages
        if self.pause_us < 0 or not 0 <= self.wait_stages < limit:
            raise ValueError('invalid stage interval or merge span')


def matrix(suite, world=64, local_world=8):
    """Original families; native is an explicit adaptation of the jetty axis."""
    if suite == 'bandwidth':
        planes = ('fullmesh_only',) if world == 8 else ('clos_only', 'fullmesh_only', 'clos_fullmesh')
        for plane, bs, direction, builder, pack, batch in product(
                planes, (256, 512, 1024), ('read', 'write'), ('simt', 'simd', 'single'), range(1, 5), (4, 8, 16, 32)):
            yield Case(suite=suite, world=world, plane=plane, bs=bs, direction=direction,
                       dtype='fp8_scale' if direction == 'read' else 'bf16', builder=builder, pack=pack, batch=batch,
                       read_working_set_mib=128 if direction == 'read' else 0)
    elif suite == 'controls':
        for scope, layout, bs, direction, builder, pack, batch in product(
                ('expert_peer', 'peer'), ('direct', 'pre_aggregated'), (256, 512, 1024),
                ('read', 'write'), ('single', 'simt', 'simd'), range(1, 5), (4, 8, 16, 32)):
            yield Case(suite=suite, world=world, plane='clos_only', scope=scope, layout=layout,
                       bs=bs, direction=direction, dtype='fp8_scale' if direction == 'read' else 'bf16',
                       builder=builder, pack=pack, batch=batch,
                       read_working_set_mib=128 if direction == 'read' else 0)
    elif suite == 'grouped':
        for bs, direction, pack, mode in product((32, 64, 128, 256, 512), ('read', 'write'), range(1, 5),
                                                ('group32p', 'flat64p')):
            yield Case(suite=suite, world=world, bs=bs, direction=direction,
                       dtype='fp8_scale' if direction == 'read' else 'bf16', pack=pack, mode=mode,
                       read_working_set_mib=128 if direction == 'read' else 0)
    elif suite == 'paced':
        for bs, direction, dtype, mode, pack, pause in product(
                (32, 64, 128, 256, 512, 1024), ('read', 'write'), ('bf16', 'fp8_scale'),
                ('flat64p', 'group32p', 'group32p_nodrain'), range(1, 5), (10, 13, 15)):
            if mode != 'flat64p' and bs < 256:
                continue
            stages = 6 * ((bs + 255) // 256)
            limit = stages // 2 if mode == 'group32p' else stages
            for wait in range(min(4, limit)):
                yield Case(suite=suite, world=world, bs=bs, direction=direction, dtype=dtype,
                           mode=mode, pack=pack, pause_us=pause, wait_stages=wait, scope='peer',
                           read_working_set_mib=128 if direction == 'read' else 0)
    elif suite == 'probe':
        planes = tuple(plane for plane, enabled in (
            ('fullmesh_only', local_world >= 2), ('clos_only', world > local_world)) if enabled)
        for plane, direction, builder, sges, probe in product(
                planes, ('read', 'write'), ('simt', 'simd'), range(1, 5), ('normal', 'wrap')):
            if probe == 'wrap' and sges == 1:
                continue
            yield Case(suite=suite, world=world, local_world=local_world, plane=plane,
                       direction=direction, builder=builder, pack=sges, probe=probe)
    else:
        raise ValueError(f'unknown suite: {suite}')


def placement(c):
    """Return (stage, route ID) lists per directed edge, in the source ordering.

    TileXR assigns six experts per rank, permutes each expert's token slots by
    an odd stride, and optionally maps remote peers onto a node gateway.
    """
    c.validate()
    edges = defaultdict(list)
    blocks = (c.bs + 255) // 256
    stride = (c.bs // 64 + 1) | 1
    # FullMesh uses the same EP64 stimulus, retaining only the first node.
    for expert in range(64 * 6):
        sender = expert // 6
        if sender >= c.world:
            continue
        for m in range(c.bs):
            slot = m * stride % c.bs
            route = (slot * 6 + expert % 6) * 64 + sender
            peer = route // (c.bs * 6)
            if peer >= c.world or peer == sender:
                continue
            local = peer // 8 == sender // 8
            if (c.plane == 'clos_only' and local) or (c.plane == 'fullmesh_only' and not local):
                continue
            if c.layout == 'pre_aggregated':
                peer = peer // 8 * 8 + (sender + peer // 8) % 8
            edges[sender, peer].append(((expert % 6) * blocks + m // 256, route))
    return edges


def plans(c):
    """Construct disjoint send/receive slots and all owner operation streams."""
    if c.suite == "probe":
        return probe_plans(c)
    edges = placement(c)
    outgoing, incoming = [[] for _ in range(c.world)], [[] for _ in range(c.world)]
    packets = [[] for _ in range(c.world)]
    for (sender, peer), rows in sorted(edges.items()):
        src, dst = len(outgoing[sender]), len(incoming[peer])
        outgoing[sender].extend(route for _, route in rows)
        incoming[peer].extend(route for _, route in rows)
        i = 0
        while i < len(rows):
            n = 1
            while n < c.pack and i + n < len(rows) and (c.scope == 'peer' or rows[i + n][0] == rows[i][0]):
                n += 1
            stage = rows[i + n - 1][0]
            # TileXR keeps the expert rank as initiator: WRITE combines to the
            # origin; READ dispatches from the origin into the expert's rows.
            packets[sender].append((peer, src + i, dst + i, n, stage))
            i += n
    if c.direction == 'read':
        outgoing, incoming = incoming, outgoing
    # Only discrete local SGE slots have guards; the remote side stays contiguous.
    source_stride = 2 if c.scatter and c.direction == 'write' else 1
    receive_stride = 2 if c.scatter and c.direction == 'read' else 1
    outgoing = [[v for route in ids for v in ((route, -1) if source_stride == 2 else (route,))] for ids in outgoing]
    incoming = [[v for route in ids for v in ((route, -1) if receive_stride == 2 else (route,))] for ids in incoming]
    source_rows = max(map(len, outgoing))
    region_bytes = (source_rows + max(map(len, incoming))) * c.row_bytes
    result = []
    for rank, rank_packets in enumerate(packets):
        owners = [[] for _ in range(c.owner_count)]
        lane_sequence = [0, 0]
        peer_sequence = defaultdict(int)
        for peer, local, remote, count, stage in rank_packets:
            phase = int(peer // 32 != rank // 32) if c.mode != 'flat64p' else 0
            if c.suite == 'paced' and c.mode != 'flat64p':
                stage = phase * (c.stages // 2) + stage // 2
            owner = peer % OWNERS
            if c.jetties != 'native':
                six, two = jetty_counts(c.jetties)
                if peer // 8 == rank // 8:
                    owner = six + two + (peer - rank - 1) % 8
                else:
                    seq = peer_sequence[peer]
                    peer_sequence[peer] += 1
                    lane = int(two > 0 and (seq + rank + peer // 8) % 4 == 0)
                    owner = (six if lane else 0) + lane_sequence[lane] % (two if lane else six)
                    lane_sequence[lane] += 1
            owners[owner].append((phase, stage, peer, local, remote, count))
        operations, bounds = [], [0]
        for tasks in owners:
            tasks.sort(key=lambda t: (t[0], t[1], (t[2] - rank - 1) % c.world, t[3]))
            phases = (0, 1) if c.mode == 'group32p' else (None,)
            for phase in phases:
                selected = [t for t in tasks if phase is None or t[0] == phase]
                if c.suite == 'paced':
                    begin = phase * (c.stages // 2) if phase is not None else 0
                    end = begin + c.stages // 2 if phase is not None else c.stages
                    limit_doorbell = c.plane == 'clos_only'
                    pending = 0
                    for stage in range(begin, end):
                        operations.append((WAIT, 0, 0, 0, 0, stage))
                        for _, st, peer, local, remote, n in selected:
                            if st == stage:
                                operations.append(_copy(c, peer, local, remote, n, source_rows))
                                pending += 1
                                if limit_doorbell and pending == c.batch:
                                    operations.append((COMMIT, 0, 0, 0, 0, 0))
                                    pending = 0
                        group_end = (stage - begin + 1) % (c.wait_stages + 1) == 0 or stage + 1 == end
                        if group_end and (pending or not limit_doorbell):
                            operations.append((COMMIT, 0, 0, 0, 0, 0))
                            pending = 0
                else:
                    pending = 0
                    token_batch = (8 if c.pack == 1 else 16) if c.suite == 'grouped' else None
                    limit = token_batch or c.batch
                    for _, _, peer, local, remote, count in selected:
                        while count:
                            n = min(count, limit - pending) if token_batch else count
                            operations.append(_copy(c, peer, local, remote, n, source_rows))
                            pending += n if token_batch else 1
                            local, remote, count = local + n, remote + n, count - n
                            if pending == limit:
                                operations.append((COMMIT, 0, 0, 0, 0, 0))
                                pending = 0
                    operations.append((COMMIT, 0, 0, 0, 0, 0))
                operations.append((DRAIN, 0, 0, 0, 0, 0))
            bounds.append(len(operations))
        result.append(dict(operations=operations, bounds=bounds, source_ids=outgoing[rank],
                           receive_ids=incoming[rank], source_rows=source_rows, region_bytes=region_bytes))
    return memory_slots(c, result)


def _copy(c, peer, local, remote, n, source_rows):
    if c.scatter:
        local *= 2
    if c.direction == 'write':
        remote += source_rows
    else:
        local += source_rows
    sges = (n if c.scatter else -n) if c.builder != 'single' else 0
    return COPY, peer, local * c.row_bytes, remote * c.row_bytes, n * c.row_bytes, sges


def memory_slots(c, table):
    """Rotate symmetric subregions until each rank's READ source exceeds L2."""
    min_source = min(sum(route >= 0 for route in p['source_ids']) * c.row_bytes for p in table)
    slots = c.read_working_set_mib * (1 << 20) // min_source + 1 if c.read_working_set_mib else 1
    for p in table:
        p.update(slot_bytes=p['region_bytes'], slots=slots,
                 read_source_bytes=min_source * slots if c.direction == 'read' else 0)
        p['region_bytes'] *= slots
    return table


def describe(c):
    return dict(case=asdict(c), construction_only=True, backend_constraint=c.backend_constraint(),
                row_bytes=c.row_bytes, stages=c.stages)


def probe_plans(c):
    """One CTP ring edge per rank, with optional guards between local SGEs."""
    c.validate()
    local_rows = c.sge_stride * c.pack
    source_rows = local_rows if c.direction == 'write' else c.pack
    receive_rows = local_rows if c.direction == 'read' else c.pack
    result = []
    for rank in range(c.world):
        # FullMesh rings stay within each host, CLOS rings connect matching local ranks.
        if c.plane == 'fullmesh_only':
            host = rank // c.local_world * c.local_world
            peer = host + (rank + 1) % c.local_world
            sender = host + (rank - 1) % c.local_world
        else:
            peer = (rank + c.local_world) % c.world
            sender = (rank - c.local_world) % c.world
        if c.direction == 'read':
            peer = sender
        source = [rank * 4 + i for i in range(c.pack)]
        incoming = [sender * 4 + i for i in range(c.pack)]
        if c.scatter and c.direction == 'write':
            source = [v for value in source for v in (value, -1)]
        elif c.scatter:
            incoming = [v for value in incoming for v in (value, -1)]
        copy = (COPY, peer, 0 if c.direction == 'write' else source_rows * c.row_bytes,
                source_rows * c.row_bytes if c.direction == 'write' else 0,
                c.pack * c.row_bytes, c.pack if c.scatter else -c.pack)
        ops = ([(PAD_WRAP, 0, 0, 0, 0, 0)] if c.probe == 'wrap' else []) + [copy, (COMMIT, 0, 0, 0, 0, 0), (DRAIN, 0, 0, 0, 0, 0)]
        # Probe one owner to avoid empty-owner padding and isolate the SQ/CQ under test.
        owner = 0
        if c.jetties != 'native':
            six, two = jetty_counts(c.jetties)
            owner = (six if two and rank % 4 == 0 else 0)
        bounds = [0] * (owner + 1) + [len(ops)] * (c.owner_count - owner)
        result.append(dict(operations=ops, bounds=bounds, source_ids=source, receive_ids=incoming,
                           source_rows=source_rows, region_bytes=(source_rows + receive_rows) * c.row_bytes))
    return memory_slots(c, result)
