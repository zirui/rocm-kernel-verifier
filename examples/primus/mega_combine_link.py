"""One live BF16 top-1 route, same payload row across three calls, alternating flag banks."""
import ast
from types import SimpleNamespace as NS

from rocm_kernel_verifier.protocol import check_protocol


def _lane_trace(program, lane, bank, epoch):
    """Execute the trusted consumer body for token 0, top-1, H=512: one 8-BF16 load per lane."""
    trace = []

    def load(resource, index, **kw):
        if resource == 'tokens' and index == 0:
            return 128
        if resource == 'indices' and index == 0:
            return 0
        if (resource, index, kw) != ('payload', lane * 8, dict(vec_width=8, dtype='bf16', cache_modifier=19)):
            raise ValueError('unmodeled consumer load')
        trace.append('read')
        return 0  # only access order matters, not the reduction's arithmetic

    def write_output(value, resource, index):
        if (resource, index) != ('out', lane * 8):
            raise ValueError('unmodeled consumer store')

    def poll(addr, slot, expected, scope, rank, tag):
        if (addr, slot, expected, scope, rank) != ('flags', 128 * bank, epoch, 'sys', 0):
            raise ValueError('unmodeled poll')
        trace.append('poll')

    fx = NS(Int32=int, Int64=int, T=NS(vec=lambda *args: None, f32='f32', bf16='bf16', i32='i32', i64='i64'),
            gpu=NS(barrier=lambda: trace.append('barrier')), arith=NS(extf=lambda _, x: x, trunc_f=lambda _, x: x))
    env = dict(fx=fx, arith=NS(select=lambda cond, a, b: a if cond else b), cast=lambda x, _: x,
               range_constexpr=range, const_expr=bool, buffer_load=load, buffer_store=write_output,
               spin_until_flag_reaches=poll, is_primary_route=lambda ids, j, n: ids == [0] and j == 0,
               _WARP=64, _NUM_WARPS=8, _PVEC=8, thread_index=lane, reduce_block_idx=0, num_reduce_warps=4096,
               num_topk=1, hidden=512, num_experts=2, num_experts_per_rank=1, num_max_routes=128, rank=0,
               num_tokens_res='tokens', topk_indices_res='indices', combine_token_res='payload', output_res='out',
               reduce_flag_base='flags', reduce_bank=128*bank, epoch=epoch, has_grad_gate=False)
    exec(program, env)
    if sorted(trace) != (['barrier', 'poll', 'read'] if lane == 0 else ['barrier', 'read']):
        raise ValueError(f'unmodeled consumer trace: {trace}')
    return trace


def combine_link(tree, *, quiescent, initial=(0, 0)):
    # push_rows is the nested body in combine_bf16_tile. Its routing tables for this
    # concrete input all map row zero to slot zero on the peer. Model one wave's payload.
    fn = next(n for n in ast.walk(tree) if getattr(n, 'name', '') == 'push_rows')
    push = compile(ast.Module(body=fn.body, type_ignores=[]), 'push_rows', 'exec')
    reduce = next(n for n in tree.body if getattr(n, 'name', '') == 'topk_reduce_bf16_tile')
    consume = compile(ast.Module(body=reduce.body, type_ignores=[]), reduce.name, 'exec')
    lanes = range(64)
    tasks = {lane: [] for lane in lanes}
    tasks['push'] = producer = []
    links = {}
    flags = list(initial)
    for i in range(3):
        bank, expected = 1 - i % 2, 1 + i // 2
        ready, done = ('ready', bank, expected), ('done', i)
        for lane in lanes:
            links[ready, lane] = ('row0', lane)
            if lane:
                links['join', i, lane] = ('row0', lane)
        if flags[bank] >= expected:
            return dict(status='fail', reason='stale flag satisfies next wait', bank=bank, expected=expected)

        def store(addr, index, value, *, scope):
            if (addr, index, value, scope) != ('flags', 128 * bank, expected, 'sys'):
                raise ValueError('unexpected flag store')
            flags[bank] = value
            producer.extend(('give_fresh' if lane == 0 else 'give', (ready, lane)) for lane in lanes)

        env = dict(fold_rows=[0], num_topk=1, epoch=expected, reduce_bank=bank*128, reduce_flag_addr='flags',
                   pool_row_to_recv_token_res=[0], recv_token_to_pool_rows_res=[0], pool_row_to_route_res=[0],
                   range_constexpr=range, buffer_load=lambda arr, index, **kw: arr[index], st=store,
                   push_payload=lambda fold, rows, dst: producer.append(('async_write', f'row{dst}')),
                   fx=NS(Int32=int, T=NS(i32=int), rocdl=NS(
                       s_waitcnt=lambda k: producer.append(('drain' if k == 0 else 'unknown', 'row0')))))
        exec(push, env)
        # The poll grants all shares to lane 0. The collective barrier hands one to each peer.
        for lane in lanes:
            reader = tasks[lane]
            try:
                trace = _lane_trace(consume, lane, bank, expected)
            except (NameError, AttributeError, TypeError, ValueError, IndexError, KeyError) as exc:
                return dict(status='incomplete', reason=str(exc), lane=lane)
            for event in trace:
                if event == 'poll':
                    reader.extend(('take', (ready, peer)) for peer in lanes)
                elif event == 'read':
                    reader.append(('read', 'row0'))
                elif lane == 0:
                    reader.extend(('give', ('join', i, peer)) for peer in lanes if peer)
                else:
                    reader.append(('take', ('join', i, lane)))
        if i != 2:
            if not quiescent:
                return dict(status='incomplete', reason='no proof last reader precedes next payload reuse')
            for lane in lanes:
                links[done, lane] = ('row0', lane)
                tasks[lane].append(('give', (done, lane)))
                producer.append(('take', (done, lane)))
    return check_protocol(tasks, {'row0': ['push'] * len(lanes)}, links)
