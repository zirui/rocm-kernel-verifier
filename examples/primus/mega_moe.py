"""torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_moe TOKENS"""
import json
import os
import sys

import torch
import torch.distributed as dist

from rocm_kernel_verifier.correctness import compare_outputs
from rocm_kernel_verifier.handoff import check_handoff, check_permutation


def main(tokens):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    from primus_turbo.flydsl.mega.bf16.symm_buffer import get_symm_buffer_for_mega_moe
    from primus_turbo.pytorch.ops.moe import fused_mega_moe_stage1, fused_mega_moe_stage2

    if dist.get_world_size() != 2 or not torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx950"):
        raise RuntimeError("fixture requires intranode EP2 on gfx950")
    # One expert per rank; route every token to the peer. Both FC1 halves and FC2 are identity.
    eye = torch.eye(256, dtype=torch.bfloat16, device="cuda")
    w1, w2 = eye.repeat(2, 1)[None], eye[None]
    token = torch.arange(tokens, device="cuda")
    x = ((token % 7 + 1 + rank) / 8).bfloat16()[:, None].expand(-1, 256).contiguous()
    idx = torch.full((tokens, 1), 1 - rank, dtype=torch.int64, device="cuda")
    weight = torch.ones_like(idx, dtype=torch.float32)
    l1, dw, handle = fused_mega_moe_stage1(x, idx, weight, w1, dist.group.WORLD)
    # ep_intranode.topk_reduce_bf16_tile loops up to NUM_TOKENS_PER_RANK[rank].
    extent = get_symm_buffer_for_mega_moe().num_tokens_per_rank[rank].item()
    link = check_handoff("router: topk_idx rows", "combine: topk_reduce",
                         given=range(idx.size(0)), taken=range(extent))
    count = handle.num_tokens_per_expert.item()
    # The prologue chooses the row order. Check the route permutation before using it to undo packing.
    routes = handle.pool_row_to_route[:tokens]
    mapping = check_permutation(routes, tokens)
    ok = count == tokens and mapping['status'] == 'pass'
    report = dict(rank=rank, tokens=tokens, dispatched=count, route_map=mapping, link=link)
    if ok:
        peer = ((routes % 7 + 2 - rank) / 8).bfloat16()[:, None].expand(-1, 512)
        fc1 = compare_outputs(l1[:tokens], peer, atol=0, rtol=0)
        report["dispatch_fc1"] = fc1.status
        ok = fc1.passed
    ok = ok and link["status"] == "pass"
    ready = torch.tensor(int(ok), device="cuda")
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if ready.item():
        y = fused_mega_moe_stage2(l1, dw, handle, idx, weight, w2, dist.group.WORLD)
        ref = (torch.nn.functional.silu(x.float()) * x.float()).bfloat16()
        result = compare_outputs(y, ref, atol=0.004, rtol=0)
        report.update(output=result.status, max_abs_error=result.max_abs_error)
        ok = result.passed
    print(json.dumps(report), flush=True)
    dist.destroy_process_group()
    return 0 if ready.item() and ok else 1


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1])))
