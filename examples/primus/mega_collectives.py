"""Profile pinned Primus test cases; put the matching Primus checkout (including tests) on PYTHONPATH."""
import json
import os
import sys

import torch
import torch.distributed as dist

from tests.pytorch.ops.test_a2a_gemm import check_a2a_gemm
from tests.pytorch.ops.test_ag_gemm import check_ag_gemm
from tests.pytorch.ops.test_gemm_a2a import check_gemm_a2a
from tests.pytorch.ops.test_gemm_rs import check_gemm_rs
from tests.pytorch.ops.test_mega_attn_a2a import check_a2a, check_forward, check_op


if __name__ == '__main__':
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    group, failures = dist.group.WORLD, []
    assert group.size() == 2
    shape = dict(heads=(1, 16, 0, 0), d=128, batch=1, seq_local=512, qkv_format='sbhd')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        if sys.argv[1] == 'a2a_gemm':
            check_a2a_gemm(group, failures, **shape, N=1024, save_o=True)
        elif sys.argv[1] == 'collective':
            check_gemm_a2a(group, failures, **shape, K=1024)
            check_ag_gemm(group, failures, dims='small', T=300)
            check_gemm_rs(group, failures, dims='small', T=300)
        elif sys.argv[1] == 'protocol_tile':
            from primus_turbo.flydsl.fused_collective_gemm.workspace import get_collective_gemm_workspace
            from primus_turbo.flydsl.mega_attn.a2a_kernel import ulysses_a2a_heads_to_seq

            g = torch.Generator(device='cuda').manual_seed(107)
            ref = torch.randn(256, 2, 8, generator=g, device='cuda', dtype=torch.bfloat16)
            out = torch.full_like(ref[:128], float('nan'))
            ws = get_collective_gemm_workspace(group, 4096)
            ulysses_a2a_heads_to_seq([ref[:, rank:rank+1].contiguous()], [out], ws, seq_chunk=128)
            if not torch.equal(out, ref[rank*128:(rank+1)*128]):
                failures.append('heads_to_seq tile payload mismatch')
        elif sys.argv[1] == 'attention':
            check_forward(group, 32, 4, 128, 128, 128**-0.5, 1024, 256, 1, failures)
            check_a2a(group, 32, 4, 128, 128, 1024, 256, failures)
            check_op(group, 32, 4, 128, 128, 128**-0.5, 1024, 256, failures)
        else:
            raise ValueError(sys.argv[1])
        torch.cuda.synchronize()
    names = sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})
    print(json.dumps(dict(rank=rank, kernels=names, failures=failures)), flush=True)
    dist.destroy_process_group()
    raise SystemExit(bool(failures))
