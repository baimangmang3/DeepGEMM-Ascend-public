"""CPU-only reference over the actual packed random weights and dispatched FP8 activations."""
import numpy as np
import torch

FP4 = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], dtype=np.float32)

def linear(x, packed, shared, scale):
    # Decode in output-channel strips to bound temporary memory for a 7168-wide weight.
    ys=[]
    for rows in packed.split(256):
        if shared:
            unit=rows.view(torch.float8_e4m3fn).float()
        else:
            bits=rows.view(torch.uint8).numpy()
            unit=np.empty((*bits.shape[:-1],bits.shape[-1]*2),dtype=np.float32)
            unit[...,::2]=FP4[bits & 15]
            unit[...,1::2]=FP4[bits >> 4]
            unit=torch.from_numpy(unit)
        ys.append((x @ unit.T)*scale)
    return torch.cat(ys,dim=-1).bfloat16().float()

def expert(x, pair, shared, weight, impl, limit, scale=2.**-6):
    first=linear(x,pair[0],shared,scale)
    gate,up=first.chunk(2,-1)
    gate,up=gate.clamp(max=limit),up.clamp(-limit,limit)
    act=torch.nn.functional.silu(gate)*up
    if impl=='pod': act=act*weight
    blocks=act.reshape(*act.shape[:-1],-1,32)
    mx=blocks.abs().amax(-1,keepdim=True)
    exponent=(torch.ceil(torch.log2(mx.clamp_min(1e-4)/448)) if impl=='pod' else
              torch.floor(torch.log2(mx.clamp_min(2.**-119)))-8)
    sf=torch.exp2(exponent)
    mid=((blocks/sf).clamp(-448,448).to(torch.float8_e4m3fn).float()*sf).flatten(-2)
    out=linear(mid,pair[1],shared,scale)
    return out if impl=='pod' else out*weight

def check(buf, y, raw, all_ids, sample, cpu_group, impl, limit):
    import torch.distributed as dist
    rank,ep=dist.get_rank(cpu_group),dist.get_world_size(cpu_group)
    h=y.shape[-1]
    nroutes=all_ids.shape[-1]
    # Read the exact quantized input and E8M0 used by the benchmark itself.
    d=buf.x.view(torch.uint8)[sample].cpu().view(torch.float8_e4m3fn).float()
    s=buf.x_sf.view(torch.uint8).reshape(-1,h//32)[sample].cpu().float()-127
    qx=(d.reshape(len(sample),-1,32)*torch.exp2(s).unsqueeze(-1)).reshape(-1,h)
    peers=[torch.empty_like(qx) for _ in range(ep)]
    dist.all_gather(peers,qx,group=cpu_group)
    xs=torch.stack(peers).reshape(-1,h)
    ids=all_ids.reshape(len(xs),nroutes)
    result=torch.zeros_like(xs)
    for gid,pair in raw["routed"].items():
        rows,slots=torch.where(ids==gid)
        if len(rows):
            result.index_add_(0,rows,expert(xs[rows],pair,False,1./nroutes,impl,limit))
    dist.all_reduce(result,group=cpu_group)
    sl=slice(rank*len(sample),(rank+1)*len(sample))
    ref=(result[sl]+expert(qx,raw["shared"],True,1.,impl,limit)).bfloat16().float()
    got=y[sample].cpu().float()
    per=(got-ref).norm(dim=-1)/ref.norm(dim=-1).clamp_min(1e-12)
    cosine=torch.nn.functional.cosine_similarity(got,ref,dim=-1)
    return {"sample_rrmse":per.tolist(),"sample_cosine":cosine.tolist(),
            "max_abs":float((got-ref).abs().max()),"tokens":sample.cpu().tolist()}
