"""EP2 MXFP8: check the workspace returned for each successive T before dispatching."""
import json
import os
import sys

import torch
import torch.distributed as dist

from rocm_kernel_verifier.correctness import compare_outputs
from rocm_kernel_verifier.handoff import check_handoff


def main(shapes):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    from primus_turbo.flydsl.mega.fp8.symm_buffer import get_symm_buffer_for_mega_moe
    from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import fused_mega_moe_fp8_stage1, fused_mega_moe_fp8_stage2

    if dist.get_world_size() != 2 or not torch.cuda.get_device_properties(rank).gcnArchName.startswith('gfx950'):
        raise RuntimeError('fixture requires intranode EP2 on gfx950')
    eye = torch.eye(256, 1024, dtype=torch.bfloat16, device='cuda')
    w1, w2 = eye.repeat(2, 1)[None], eye.T.contiguous()[None]
    for t in shapes:
        idx = torch.full((t, 1), 1 - rank, device='cuda', dtype=torch.int64)
        # Same request as the public stage1; do not launch into an incompatible cached layout.
        symm = get_symm_buffer_for_mega_moe(dist.group.WORLD, num_experts=2, num_max_tokens_per_rank=t,
                                           num_topk=1, hidden=1024, intermediate_hidden=256, use_mxfp8=True)
        bound = symm.num_tokens_per_rank[rank].item()
        link = check_handoff('router: topk_idx rows', 'MXFP8 combine: reduce', given=range(idx.size(0)), taken=range(bound))
        ready = torch.tensor(int(link['status'] == 'pass'), device='cuda')
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        report = dict(rank=rank, tokens=t, link=link)
        if ready.item():
            x = torch.zeros(t, 1024, device='cuda', dtype=torch.bfloat16)
            x[:, :256] = (torch.arange(t, device='cuda') % 2 + 1 + rank)[:, None] / 4
            weight = torch.ones_like(idx, dtype=torch.float32)
            stage = fused_mega_moe_fp8_stage1(x, idx, weight, w1, dist.group.WORLD)
            y = fused_mega_moe_fp8_stage2(*stage, idx, weight, w2, dist.group.WORLD)
            ref = (torch.nn.functional.silu(x.float()) * x.float()).bfloat16()
            value = compare_outputs(y, ref, atol=0, rtol=0.1)
            report.update(output=value.status, max_abs_error=value.max_abs_error)
            ready.fill_(int(value.passed))
            dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        print(json.dumps(report), flush=True)
        if not ready.item():
            break
    dist.destroy_process_group()
    return 0 if ready.item() else 1


if __name__ == '__main__':
    raise SystemExit(main([int(t) for t in sys.argv[1:]] or [128, 127]))
