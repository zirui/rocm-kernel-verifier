"""One live BF16 top-1 route, same payload row across three calls, alternating flag banks."""
import ast
from types import SimpleNamespace

from rocm_kernel_verifier.protocol import check_protocol


def combine_link(tree, *, quiescent, initial=(0, 0)):
    # push_rows is the nested body in combine_bf16_tile. Its routing tables for this
    # concrete input all map row zero to slot zero on the peer. Model one wave's payload.
    fn = next(n for n in ast.walk(tree) if getattr(n, 'name', '') == 'push_rows')
    push = compile(ast.Module(body=fn.body, type_ignores=[]), 'push_rows', 'exec')
    reduce = next(n for n in tree.body if getattr(n, 'name', '') == 'topk_reduce_bf16_tile')
    wait, = [n for n in ast.walk(reduce) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'spin_until_flag_reaches']
    if [ast.unparse(a) for a in wait.args[:4]] != ['reduce_flag_base', 'reduce_bank + route_base + fx.Int32(j)', 'epoch', "'sys'"]:
        return dict(status='incomplete', reason='unmodeled poll')
    producer, reader, links = [], [], {}
    flags = list(initial)
    for i in range(3):
        bank, expected = 1 - i % 2, 1 + i // 2
        ready, done = ('ready', bank, expected), ('done', i)
        links[ready] = ('row0', 0)
        if flags[bank] >= expected:
            return dict(status='fail', reason='stale flag satisfies next wait', bank=bank, expected=expected)

        def store(addr, index, value, *, scope):
            if (addr, index, value, scope) != ('flags', 128 * bank, expected, 'sys'):
                raise ValueError('unexpected flag store')
            flags[bank] = value
            producer.append(('give', ready))

        env = dict(fold_rows=[0], num_topk=1, epoch=expected, reduce_bank=bank*128, reduce_flag_addr='flags',
                   pool_row_to_recv_token_res=[0], recv_token_to_pool_rows_res=[0], pool_row_to_route_res=[0],
                   range_constexpr=range, buffer_load=lambda arr, index, **kw: arr[index], st=store,
                   push_payload=lambda fold, rows, dst: producer.append(('async_write', f'row{dst}')),
                   fx=SimpleNamespace(Int32=int, T=SimpleNamespace(i32=int), rocdl=SimpleNamespace(
                       s_waitcnt=lambda k: producer.append(('drain' if k == 0 else 'unknown', 'row0')))))
        exec(push, env)
        reader.extend([('take', ready), ('read', 'row0')])
        if i != 2:
            if not quiescent:
                return dict(status='incomplete', reason='no proof last reader precedes next payload reuse')
            links[done] = ('row0', 0)
            reader.append(('give', done))
            producer.append(('take', done))  # both ranks have finished the measured call
    return check_protocol({'push': producer, 'reduce': reader}, {'row0': ['push']}, links)
