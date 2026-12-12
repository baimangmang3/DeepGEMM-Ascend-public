"""Capture steady-state Flash A8W4 MegaMoE timer0 and timer1 on EP16/32/64.

Launch with torchrun on each node (one process per NPU) in the CANN environment
with deep_gemm_pod installed. Set MEAN_BS to the per-rank mean, EXTRA to 0 or 1
redundant expert per rank, and CASE_OUTPUT to a fresh directory for each run.
Each rank writes its timer0 metrics, raw timer1 buffer and aligned trace.
"""

import json, os, statistics
from pathlib import Path
import torch
import torch_npu
import torch.distributed as dist
import deep_gemm_pod as ops
from deep_gemm_pod.mega.timer import allocate_timer,export_trace
from deep_gemm_pod.mega.clock_align import ClockAlign
H,I,E,K,LIMIT=5120,2304,384,6,10.

def sizes_for(ep,mean):
    delta=round(mean*.2)
    d=[round(delta*j/(ep//2-1)) for j in range(ep//2)]
    return [mean+sign*x for x in d for sign in (1,-1)]

def route(rank,sizes,redundant):
    ep=len(sizes); local=E//ep
    j=torch.arange(sum(sizes[:rank])*K,sum(sizes[:rank+1])*K)
    gid=j%ep*local+(j//ep)%local
    owner=gid//local; offset=gid%local
    phys=owner*(local+redundant)+offset
    if redundant:
        use=(offset==0)&((j//E)%2==1)
        phys=torch.where(use,(owner-1).remainder(ep)*(local+1)+local,phys)
    return gid.reshape(-1,K),phys.reshape(-1,K)

def weights(gids,shared):
    pairs=[]
    for proj,(n,k) in enumerate([(2*I,H),(H,I)]):
        packed=torch.empty((len(gids),n,k if shared else k//2),dtype=torch.uint8,device="npu")
        for i,gid in enumerate(gids):
            torch.npu.manual_seed(110000+(1000 if shared else gid)*2+proj)
            if shared:
                a=torch.randn((n,k),dtype=torch.bfloat16,device="npu").to(torch.float8_e4m3fn).view(torch.uint8)
            else:
                a=torch.randint(-128,128,(n,k//2),dtype=torch.int8,device="npu").view(torch.uint8)
            packed[i].copy_(a)
        scale=torch.full((len(gids),n,k//32),121,dtype=torch.uint8,device="npu").view(torch.int16)
        w=packed.view(torch.float8_e4m3fn if shared else torch.int8)
        pairs.append((w[0],scale[0]) if shared else (w,scale))
    return pairs

def main():
    mean,red,output=int(os.environ["MEAN_BS"]),int(os.environ["EXTRA"]),Path(os.environ["CASE_OUTPUT"])
    rank,ep,lid=(int(os.environ[k]) for k in ("RANK","WORLD_SIZE","LOCAL_RANK"))
    torch.set_num_threads(1);torch.npu.set_device(lid)
    dist.init_process_group("hccl"); group=dist.group.WORLD
    cpu_group=dist.new_group(backend="gloo");barrier=dist.barrier
    local=E//ep
    sizes=sizes_for(ep,mean);bs=sizes[rank]
    gids=list(range(rank*local,(rank+1)*local))+([((rank+1)%ep)*local] if red else [])
    logical,physical=route(rank,sizes,red)
    sample=[0,bs-1]
    all_ids=torch.stack([route(i,sizes,red)[0][[0,-1]] for i in range(ep)])
    selected=set(all_ids.flatten().tolist())
    dense_samples=torch.tensor(sample,device="npu")
    outdir=output/f"rank-{rank:02}"
    outdir.mkdir(parents=True,exist_ok=True)
    metrics=dict(rank=rank,ep=ep,bs=mean,actual_bs=bs,all_rank_bs=sizes,peak_mean=max(sizes)/mean,
                 extra=red,physical_to_logical=gids,logical_experts=E,physical_experts=E+ep*red,
                 impl="native_A8W4",package=ops.__file__)
    (outdir/"mapping.json").write_text(json.dumps(metrics))
    torch.save(dict(logical=logical,physical=physical),outdir/"routing.pt")
    buf=ops.SymmBuffer(group,num_experts=E+ep*red,num_max_tokens_per_rank=max(sizes),num_topk=K,hidden=H,
                       intermediate_hidden=I,num_shared_experts=1)
    buf.topk_idx[:bs].copy_(physical);buf.topk_weights[:bs].fill_(1./K)
    raw=weights(gids,False)
    reference_weights={"routed":{gid:tuple(p[0][i].cpu() for p in raw) for i,gid in enumerate(gids[:local]) if gid in selected}}
    rw=ops.transform_weights_for_mega_moe(*raw);del raw
    raw=weights([0],True);reference_weights["shared"]=tuple(p[0].cpu() for p in raw)
    sw=ops.transform_weights_for_mega_moe(*raw);del raw
    torch.npu.manual_seed(39000+rank+mean)
    x=torch.randn((bs,H),device="npu",dtype=torch.bfloat16)
    y=torch.empty_like(x)
    def forward(timer=None, before_launch=None):
        ops.fp8_fp4_mega_moe(y,*rw,buf,shared_l1_weights=sw[0],shared_l2_weights=sw[1],
                             activation_clamp=LIMIT,low_latency=None,timer=timer,before_launch=before_launch)
    def quantize():
        q,sf=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch.float8_e4m3fn)
        buf.x[:bs].copy_(q); dst=buf.x_sf[:bs].view(torch.uint8);dst.copy_(sf.view(torch.uint8).reshape_as(dst))
    quantize()
    forward()
    torch.npu.synchronize()
    from native_reference import check as dense_check
    dense = dense_check(buf,y,reference_weights,all_ids,dense_samples,cpu_group,"pod",LIMIT)
    (outdir/"random-dense-accuracy.json").write_text(json.dumps(dense))
    if not all(0 <= err <= .025 for err in dense["sample_rrmse"]) or not all(c >= .999 for c in dense["sample_cosine"]):
        raise RuntimeError(f"random dense reference failed: {dense}")
    metrics["random_dense_max_rrmse"] = max(dense["sample_rrmse"])
    reference_weights.clear()
    barrier()
    for _ in range(5): forward()
    torch.npu.synchronize()
    for mode in ["forward", "quantize_copy_forward"]:
        events = []
        for _ in range(20):
            barrier()
            a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            a.record()
            if mode != "forward": quantize()
            forward()
            b.record()
            events.append((a,b))
        torch.npu.synchronize()
        elapsed = [a.elapsed_time(b)*1000 for a,b in events]
        metrics[mode+"_us"] = elapsed
        metrics[mode+"_median_us"] = statistics.median(elapsed)
    from torch_npu import profiler
    import csv
    profile_path = outdir / "profiler"
    exp_cfg = profiler._ExperimentalConfig(export_type=profiler.ExportType.Text,
                                            profiler_level=profiler.ProfilerLevel.Level1)
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          on_trace_ready=profiler.tensorboard_trace_handler(str(profile_path)),
                          experimental_config=exp_cfg) as prof:
        barrier()
        for _ in range(10): forward()
        torch.npu.synchronize()
        prof.step()
    kernel_us = []
    launches = set()
    for path in sorted(profile_path.rglob("kernel_details*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                name = " ".join(str(row.get(k,"")) for k in ("Name","Type","Kernel Name")).lower().replace("_","")
                if "megamoe" in name:
                    kernel_us.append(float(row["Duration(us)"]))
                    launches.add((row.get("Block Num"),row.get("Mix Block Num"),row.get("Accelerator Core")))
    if len(kernel_us) != 10 or any(x <= 0 for x in kernel_us):
        raise RuntimeError(f"missing kernel duration; inspect {profile_path}")
    metrics["profiler_kernel_us"] = kernel_us
    metrics["launch_blocks_mix_blocks_and_type"] = sorted(launches)
    base_out = y.clone()
    timer = allocate_timer(y.device)
    # The timer-enabled kernel is a separate JIT specialization.
    align = ClockAlign(group, 1500000)
    with align.launch("Flash MegaMoE timer1 warmup") as (_, release):
        forward(timer, before_launch=release)
    torch.npu.synchronize()
    timer.zero_()
    if buf._combine_urma_rows is None:
        raise RuntimeError("Flash LL capture requires prepared URMA V0 channels")
    buf._combine_urma_rows.fill_(-1)
    with align.launch("Flash MegaMoE timer1") as (alignment, release):
        forward(timer, before_launch=release)
    torch.npu.synchronize()
    torch.testing.assert_close(y,base_out,rtol=.02,atol=.01)
    # Compare hardware-issued remote writes with the physical (including replica) route.
    hosts = [None] * ep
    dist.all_gather_object(hosts, Path("/proc/sys/kernel/random/boot_id").read_text().strip(), group=cpu_group)
    counts = torch.bincount(physical.flatten() // (local + red), minlength=ep)
    single_host = len(set(hosts)) == 1
    for peer in range(ep):
        if (peer == rank if single_host else hosts[peer] == hosts[rank]):
            counts[peer] = 0
    dist.all_reduce(counts, group=cpu_group)
    issued = buf._combine_urma_rows.cpu()
    expected = int(counts[rank])
    if (issued < 0).any() or int(issued.sum()) != expected:
        raise RuntimeError(f"rank {rank}: expected {expected} URMA V0 rows, got {issued.tolist()}")
    metrics.update(combine="URMA_V0", urma_rows=int(issued.sum()), expected_urma_rows=expected)
    raw_timer = timer.cpu().numpy().reshape(-1)
    # Save the entire native timer losslessly. The fixed-capacity trace is mostly unused.
    import gzip
    def write_timer(array, name):
        with gzip.open(outdir / (name + ".gz"), "wb", compresslevel=1) as stream:
            stream.write(memoryview(array).cast("B"))
    write_timer(raw_timer, f"rank_{rank}_npu_time.bin")
    import array
    ticks=array.array("q")
    ticks.frombytes(raw_timer.tobytes())
    export_trace(ticks,outdir,rank,clock_alignment=alignment)
    (outdir/"timer0.json").write_text(json.dumps(metrics))
    barrier()
    buf.destroy()
    dist.destroy_process_group()
if __name__=="__main__":
    main()
