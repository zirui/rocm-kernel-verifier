"""Check live BF16 MoE flags and payloads through bank reuse with an empty expert/rank."""
import json
import os

import torch
import torch.distributed as dist

from rocm_kernel_verifier.handoff import check_handoff


def main():
    from primus_turbo.flydsl.mega.bf16.symm_buffer import get_symm_buffer_for_mega_moe
    from primus_turbo.pytorch.ops.moe import fused_mega_moe_stage1, fused_mega_moe_stage2

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    assert dist.get_world_size() == 2
    eye = torch.eye(256, device='cuda', dtype=torch.bfloat16)
    w1, w2 = eye.repeat(2, 1)[None], eye[None]
    for turn, t in enumerate((128, 128, 128, 127)):
        dst = turn % 2
        x = ((torch.arange(t, device='cuda') % 5 + turn + rank + 1) / 8).bfloat16()[:, None].expand(-1, 256).contiguous()
        idx = torch.full((t, 1), dst, dtype=torch.long, device='cuda')
        p = torch.ones_like(idx, dtype=torch.float32)
        l1, weights, handle = fused_mega_moe_stage1(x, idx, p, w1, dist.group.WORLD)
        ws = get_symm_buffer_for_mega_moe()
        bank, epoch = 1 - turn % 2, 1 + turn // 2
        bound = check_handoff('router', 'reduce', given=range(t), taken=range(ws.num_tokens_per_rank[rank].item()))
        checks = {'count': handle.num_tokens_per_expert.item() == (2*t if rank == dst else 0),
                  'dispatch_epoch': ws._dispatch_parity.item() == bank and ws.dispatch_flag.view(2, -1)[bank, 0].item() == 2*epoch,
                  'chunks_reset': not ws._dispatch_chunk_counter.any().item()}
        if rank == dst:
            for src in range(2):
                ref = ((torch.arange(t, device='cuda') % 5 + turn + src + 1) / 8).bfloat16()[:, None].expand(-1, 256)
                checks[f'payload_{src}'] = torch.equal(ws.dispatch_token_buffer[src*128:src*128+t], ref)
        if bound['status'] == 'pass':
            y = fused_mega_moe_stage2(l1, weights, handle, idx, p, w2, dist.group.WORLD)
            checks['reduce_epoch'] = ws._combine_parity.item() == bank and (ws.reduce_flag.view(2, -1)[bank, :t] == epoch).all().item()
            checks['output'] = torch.allclose(y, (torch.nn.functional.silu(x.float()) * x).bfloat16(), atol=0.004, rtol=0)
        print(json.dumps(dict(rank=rank, turn=turn, tokens=t, bank=bank, epoch=epoch, bound=bound, checks=checks)), flush=True)
        ok = torch.tensor(int(all(checks.values()) and bound['status'] == ('pass' if t == 128 else 'fail')), device='cuda')
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)  # snapshots complete on both ranks before reuse
        if not ok.item():
            raise RuntimeError('bank/payload control failed')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
