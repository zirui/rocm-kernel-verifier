"""torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_backward bf16|fp8"""
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

from rocm_kernel_verifier.correctness import compare_outputs


def main(mode):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    assert mode in ('bf16', 'fp8') and dist.get_world_size() == 2
    assert torch.cuda.get_device_properties(rank).gcnArchName.startswith('gfx950')
    if mode == 'fp8':
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import (
            fused_mega_moe_fp8_stage1 as stage1, fused_mega_moe_fp8_stage2 as stage2)
    else:
        from primus_turbo.pytorch.ops.moe import fused_mega_moe_stage1 as stage1, fused_mega_moe_stage2 as stage2

    # All tokens go to the peer expert. Identity projections keep the dense gradient oracle simple.
    eye = torch.eye(256, 1024, dtype=torch.bfloat16, device='cuda')
    w1, w2 = eye.repeat(2, 1).requires_grad_(), eye.T.contiguous().requires_grad_()
    b1 = torch.zeros(512, device='cuda', dtype=eye.dtype, requires_grad=True)
    b2 = torch.zeros(1024, device='cuda', dtype=eye.dtype, requires_grad=True)
    x = torch.full((128, 1024), 0.25 * (rank + 1), device='cuda', dtype=eye.dtype, requires_grad=True)
    p = torch.ones(128, 1, device='cuda', requires_grad=True)
    idx = torch.full_like(p, 1-rank, dtype=torch.long)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        state = stage1(x, idx, p, w1[None], dist.group.WORLD)
        y = stage2(*state, idx, p, w2[None], dist.group.WORLD, fc1_bias=b1[None], fc2_bias=b2[None])
        y.sum().backward()
        torch.cuda.synchronize()
    names = sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})
    print(json.dumps(dict(rank=rank, kernels=names)), flush=True)
    failed = []
    params = (w1, w2, b1, b2)
    # Input/route gradients belong to our tokens; parameter gradients belong to the peer's tokens.
    for owner in (rank, 1-rank):
        inp = torch.full_like(x, 0.25 * (owner + 1), requires_grad=True)
        gate, up = F.linear(inp.float(), w1.float(), b1.float()).chunk(2, dim=1)
        ref = p * F.linear(F.silu(gate) * up, w2.float(), b2.float())
        args = (inp, p) if owner == rank else params
        refs = torch.autograd.grad(ref.sum(), args)
        pairs = zip(('dx', 'dp', 'output'), (x.grad, p.grad, y), (*refs, ref)) if owner == rank else zip(
            ('dw1', 'dw2', 'db1', 'db2'), (a.grad for a in params), refs)
        for name, actual, expected in pairs:
            result = compare_outputs(actual, expected.to(actual.dtype), atol=0.001, rtol=0.12 if mode == 'fp8' else 0.02)
            print(json.dumps(dict(rank=rank, component=name, status=result.status, max_abs=result.max_abs_error)), flush=True)
            if not result.passed:
                failed.append(name)
    dist.destroy_process_group()
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
