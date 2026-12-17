"""Clock backend adapters. Both require successful calibration and timely release."""
from contextlib import contextmanager


class TileXRAlign:
    def __init__(self, group, lead_us, endpoint, domain, transport):
        import torch
        from tilexr import clock
        from importlib.metadata import version
        from pathlib import Path
        import hashlib

        module = Path(clock.__file__)
        self.metadata = dict(version=version("tilexr"), module=str(module),
                             module_sha256=hashlib.sha256(module.read_bytes()).hexdigest())
        self.group, self.lead_us = group, lead_us
        self.session = clock.Session(rank=group.rank(), world_size=group.size(),
                                     device=torch.npu.current_device(), endpoint=endpoint,
                                     domain=domain, transport=transport)

    @contextmanager
    def launch(self, operation):
        import torch
        import torch.distributed as dist
        info, record = {}, None

        def before_launch():
            nonlocal record
            if record is not None:
                raise RuntimeError("duplicate aligned launch")
            torch.npu.current_stream().synchronize()
            result = self.session.synchronize()
            target = self.session.deadline_after(self.lead_us * 1000)
            info.update(offset_cycles=result.local.offset_cycles,
                        error_bound_cycles=result.local.error_bound_cycles,
                        reference_cycle=target, cycles_per_us=result.cycles_per_second / 1e6,
                        generation=result.generation,
                        parent_ranks=list(result.parent_ranks),
                        edge_transports=list(result.edge_transports))
            record = self.session.sleep_at(target, stream=torch.npu.current_stream())

        yield info, before_launch
        if record is None:
            raise RuntimeError("missing aligned launch")
        released = record.read()
        flag = torch.tensor([int(released.missed_deadline)], device="npu", dtype=torch.int64)
        dist.all_reduce(flag, group=self.group)
        if flag.item():
            raise RuntimeError(f"{operation}: missed TileXR deadline")
        info["release_cycle"] = released.reference_release_cycle

    def close(self):
        self.session.close()


def create(args, group):
    if args.clock_backend == "tilexr":
        return TileXRAlign(group, args.lead_us, args.clock_endpoint,
                           args.clock_domain, args.clock_transport)
    from deep_gemm.mega.clock_align import ClockAlign
    return ClockAlign(group, args.lead_us)
