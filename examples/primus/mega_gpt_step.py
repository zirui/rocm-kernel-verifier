"""One causal GPT training step: Primus MegaMoE against Megatron MoELayer, same weights and tokens."""
import json
import logging
import os
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.training.global_vars import set_args

from primus.core.utils import logger


def main(precision):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    ep = dist.get_world_size()
    helpers = runpy.run_path(str(Path(os.environ['PRIMUS_PATH']) / 'tests/unit_tests/megatron/moe/test_mega_moe.py'))
    set_args(helpers['_create_args'](precision))
    logger._logger = logging.getLogger('mega_gpt_step')
    parallel_state.initialize_model_parallel(expert_model_parallel_size=ep)
    hidden, inter, experts_n, topk = (1024, 512, 32, 4) if ep == 8 else (256, 256, 8, 2)
    cfg = replace(helpers['_build_config'](ep, experts_n, topk), hidden_size=hidden, kv_channels=hidden//8, ffn_hidden_size=2*inter,
                  moe_ffn_hidden_size=inter, moe_shared_expert_intermediate_size=None,
                  moe_router_num_groups=None, moe_router_group_topk=None,
                  attention_dropout=0., hidden_dropout=0., masked_softmax_fusion=False,
                  bias_dropout_fusion=False, gradient_accumulation_fusion=False)
    refs, megas = helpers['_build_layers'](cfg, experts_n, 1)
    # Load the identical backbone before installing the matched upstream MoE pair.
    spec = get_gpt_layer_local_spec(num_experts=experts_n, moe_grouped_gemm=False)
    models = [GPTModel(cfg, spec, vocab_size=256, max_sequence_length=128).cuda().bfloat16() for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    torch.manual_seed(125 + rank)
    sequence = torch.randint(256, (1, 129), device='cuda')
    ids, labels = sequence[:, :-1].contiguous(), sequence[:, 1:].contiguous()
    pos = torch.arange(128, device='cuda')[None]
    mask = torch.ones(128, 128, dtype=torch.bool, device='cuda').triu(1)[None,None]
    records = []
    for i, (model, layer) in enumerate(zip(models, [refs[0], megas[0]])):
        model.decoder.layers[0].mlp = layer
        rec = {}
        def capture(mod, args, out):
            rec['mlp'] = out[0].detach().clone()
        observed_t = []
        if i:
            layer.experts.register_forward_pre_hook(lambda mod, args: observed_t.append(args[1].shape[0]))
        hook = layer.register_forward_hook(capture)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            logits = model(ids, pos, mask)
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 256), labels.flatten())
            loss.backward()
            torch.cuda.synchronize()
        hook.remove()
        kernels = {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
        signature = 'dispatch_grouped_gemm' + ('_mxfp8' if precision == 'mxfp8' else '') + '_kernel.kd'
        assert (signature in kernels) == bool(i), 'unexpected dispatch path'
        if i:
            assert observed_t == [128], observed_t
            print(json.dumps(dict(rank=rank, ep=ep, signature=signature, expert_tokens=observed_t)), flush=True)
        rec.update(loss=loss.detach(), logits=logits.detach(), router=layer.router.weight.grad.detach().clone())
        experts = layer.experts
        for j in (1, 2):
            ws = ([getattr(experts, f'fc{j}_weight').weight] if i else
                  [getattr(e, f'linear_fc{j}').weight for e in experts.local_experts])
            rec[f'dw{j}'] = torch.cat([w.grad.flatten() for w in ws])
        # Replicated params average over the EP (= DP here) ranks; experts are rank-local.
        for p in model.parameters():
            if p.grad is not None and getattr(p, 'allreduce', True):
                dist.all_reduce(p.grad)
                p.grad.div_(ep)
        before = model.output_layer.weight.detach().float().clone()
        fc2 = [experts.fc2_weight.weight] if i else [e.linear_fc2.weight for e in experts.local_experts]
        pre_fc2 = torch.cat([w.detach().flatten() for w in fc2]).float()
        torch.optim.SGD(model.parameters(), lr=0.125).step()
        rec['update_fc2'] = torch.cat([w.detach().flatten() for w in fc2]).float() - pre_fc2
        rec['update_head'] = model.output_layer.weight.detach().float() - before
        records.append(rec)
    passed = True
    for key, ref in records[0].items():
        actual = records[1][key].float()
        err = (actual - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-12)
        passed &= err < (0.25 if precision == 'mxfp8' else 0.05)
        print(json.dumps(dict(rank=rank, ep=ep, T=ids.numel(), precision=precision, component=key, relative_l2=err)), flush=True)
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
