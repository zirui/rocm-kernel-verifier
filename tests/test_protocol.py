import ast
import os
import subprocess

import pytest

from examples.primus.a2a_protocol import check_tile
from examples.primus.lds_refill import CASES, check_refill, refill_model
from examples.primus.mega_combine_link import combine_link
from examples.primus.mega_protocol import COMMON, REV, claim_model, epoch_model, scan
from rocm_kernel_verifier.protocol import check_protocol


def test_read_shares_must_return_before_reuse():
    owners = {'slot': ['p', 'p']}
    links = {('out', i): ('slot', i) for i in range(2)} | {('back', i): ('slot', i) for i in range(2)}
    tasks = {i: [('take', ('out', i)), ('read', 'slot'), ('give', ('back', i))] for i in range(2)}
    tasks['p'] = [('write', 'slot'), ('give', ('out', 0)), ('give', ('out', 1)),
                  ('take', ('back', 0)), ('take', ('back', 1)), ('write', 'slot')]
    assert check_protocol(tasks, owners, links)['status'] == 'pass'
    tasks['p'][-2:] = reversed(tasks['p'][-2:])
    assert check_protocol(tasks, owners, links)['reason'] == 'access without permission'


@pytest.mark.parametrize('write', ['write', 'async_write'])
def test_fresh_give_requires_new_completed_write_after_return(write):
    tasks = {'p': [(write, 'x'), ('drain', 'x'), ('give_fresh', 0), ('take', 1), ('give_fresh', 2)],
             'c': [('take', 0), ('give', 1), ('take', 2)]}
    links = dict.fromkeys(range(3), ('x', 0))
    assert check_protocol(tasks, {'x': ['p']}, links)['reason'] == 'no fresh write before publication'
    tasks['p'].insert(-1, ('write', 'x'))
    assert check_protocol(tasks, {'x': ['p']}, links)['status'] == 'pass'


def test_cyclic_wait_despite_locally_balanced_permissions():
    tasks = {'a': [('take', 'y'), ('give', 'x')], 'b': [('take', 'x'), ('give', 'y')]}
    result = check_protocol(tasks, {'X': ['a'], 'Y': ['b']}, {'x': ('X', 0), 'y': ('Y', 0)})
    assert result['reason'] == 'cyclic wait' and result['cycle'][0] == result['cycle'][-1]


@pytest.mark.parametrize('events,reason', [([('async_write', 'x'), ('give', 'k')], 'release without idle permission'),
    ([('async_read', 'x'), ('write', 'x')], 'conflicting pending access'),
    ([('write', 'x')], 'unmatched transfer'), ([('give', 'k'), ('give', 'k')], 'not a one-shot link'),
    ([('unknown', 'x')], 'unmodeled effect')])
def test_invalid_protocol(events, reason):
    result = check_protocol({'a': events, 'b': [('take', 'k')]}, {'x': ['a']}, {'k': ('x', 0)})
    assert result['reason'] == reason


def test_early_publication_even_if_one_schedule_reads_correct_value():
    # The lucky serialization p:give, p:write, c:take, c:read returns 42; that is not an ordering guarantee.
    tasks = {'p': [('give', 1), ('write', 'slot')], 'c': [('take', 1), ('read', 'slot')]}
    assert check_protocol(tasks, {'slot': ['p']}, {1: ('slot', 0)}) == {
        'status': 'fail', 'reason': 'access without permission', 'task': 'p', 'step': 1,
        'op': 'write', 'key': 'slot'}


@pytest.fixture
def primus():
    path = os.getenv('RKV_PRIMUS_SOURCE')
    if not path:
        pytest.skip('set RKV_PRIMUS_SOURCE to a Primus checkout containing the scan revision')
    return path


def test_pinned_scan(primus):
    rows = list(scan(primus))
    assert len({row['kernel'] for row in rows}) == len(rows) == 41
    assert [r['status'] for r in rows].count('pass') == 4
    assert [r['file_claim_subprotocol']['status'] for r in rows if 'file_claim_subprotocol' in r] == ['pass'] * 8
    assert [r['push_gather_tile']['status'] for r in rows if 'push_gather_tile' in r] == ['pass']
    assert [r['nt_b0_refill']['status'] for r in rows if 'nt_b0_refill' in r] == ['pass'] * 4
    assert [r['quiescent_top1_push_reduce']['status'] for r in rows if 'quiescent_top1_push_reduce' in r] == ['pass']


@pytest.mark.parametrize('pr', CASES)
def test_historical_refill_pair(primus, pr):
    rev, path, func = CASES[pr]
    assert check_refill(primus, rev+'^', path, func)['reason'] == 'release without idle permission'
    assert check_refill(primus, rev, path, func)['status'] == 'pass'
    if pr == '724':
        assert check_refill(primus, rev+'^', path, func, persistent=True)['status'] == 'pass'


@pytest.mark.parametrize('pr', ['713', 'dense724'])
def test_unreachable_mma_is_not_a_drain(primus, pr):
    rev, path, func = CASES['713' if pr == '713' else '724']
    if pr == 'dense724':
        path = 'gemm/gemm_bf16_kernel.py'
    assert check_refill(primus, rev, path, func)['status'] == 'pass'
    text = subprocess.check_output(['git', '-C', primus, 'show', f'{rev}^:primus_turbo/flydsl/{path}'], text=True)
    tree = ast.parse(text)
    assert refill_model(tree, func)['reason'] == 'release without idle permission'
    fn = next(n for n in tree.body if getattr(n, 'name', '') == func)
    loop = next(n for n in fn.body if isinstance(n, ast.For) and ast.unparse(n.iter) == 'range_constexpr(K_ITERS - 2)')
    barrier = next(i for i, n in enumerate(loop.body) if ast.unparse(n) == 'rocdl.s_barrier()')
    mma = next(n for n in loop.body if isinstance(n, ast.Assign) and ast.unparse(n.value).startswith(('mfma.call(', '_mma(')))
    loop.body.insert(barrier, ast.If(test=ast.Constant(False), body=[mma], orelse=[]))
    assert refill_model(tree, func)['reason'] == 'release without idle permission'
    loop.body[barrier].test = ast.Name(id='unknown_predicate', ctx=ast.Load())
    assert refill_model(tree, func)['status'] == 'incomplete'


@pytest.mark.parametrize('guard', [None, 'epoch == 1'])
def test_combine_requires_payload_every_generation(primus, guard):
    path = 'primus_turbo/flydsl/mega/bf16/ep_intranode.py'
    tree = ast.parse(subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:{path}'], text=True))
    fn = next(n for n in ast.walk(tree) if getattr(n, 'name', '') == 'push_rows')
    index = next(i for i, stmt in enumerate(fn.body) if 'push_payload(' in ast.unparse(stmt))
    if guard is None:
        del fn.body[index]
    else:
        fn.body[index] = ast.If(test=ast.parse(guard, mode='eval').body, body=[fn.body[index]], orelse=[])
    result = combine_link(ast.fix_missing_locations(tree), quiescent=True)
    assert result['status'] == 'fail' and result['reason'] == 'no fresh write before publication'
    assert result['key'][0] == ('ready', 1, 1 if guard is None else 2)


def test_combine_link_controls(primus):
    path = 'primus_turbo/flydsl/mega/bf16/ep_intranode.py'
    tree = ast.parse(subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:{path}'], text=True))
    assert combine_link(tree, quiescent=False)['status'] == 'incomplete'
    assert combine_link(tree, quiescent=True, initial=(0, 1))['reason'] == 'stale flag satisfies next wait'
    body = next(n.body for n in ast.walk(tree) if getattr(n, 'name', '') == 'push_rows')
    body.remove(next(s for s in body if ast.unparse(s) == 'fx.rocdl.s_waitcnt(0)'))
    assert combine_link(tree, quiescent=True)['reason'] == 'release without idle permission'


@pytest.mark.parametrize('mutation,status', [('late_poll', 'fail'), ('late_barrier', 'fail'),
                                         ('unknown_poll', 'incomplete')])
def test_combine_consumer_order(primus, mutation, status):
    path = 'primus_turbo/flydsl/mega/bf16/ep_intranode.py'
    tree = ast.parse(subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:{path}'], text=True))
    fn = next(n for n in tree.body if getattr(n, 'name', '') == 'topk_reduce_bf16_tile')
    loop, = [n for n in fn.body if isinstance(n, ast.While)]
    poll = next(stmt for stmt in loop.body if 'spin_until_flag_reaches(' in ast.unparse(stmt))
    barrier = next(stmt for stmt in loop.body if ast.unparse(stmt) == 'fx.gpu.barrier()')
    if mutation == 'unknown_poll':
        next(n for n in ast.walk(poll) if isinstance(n, ast.Name) and n.id == 'spin_until_flag_reaches').id = 'other_wait'
    else:
        stmt = poll if mutation == 'late_poll' else barrier
        loop.body.remove(stmt)
        loop.body.insert(-1, stmt)  # after the payload load, before advancing token
    result = combine_link(tree, quiescent=True)
    assert result['status'] == status
    if mutation == 'late_poll':
        assert (result['task'], result['op'], result['key']) == (0, 'give', ('join', 0, 1))
    elif mutation == 'late_barrier':
        assert (result['task'], result['op'], result['key']) == (1, 'read', 'row0')


@pytest.mark.parametrize('index', [0, 1, 2, 3])
def test_claim_loses_ordering(primus, index):
    tree = ast.parse(subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:{COMMON}'], text=True))
    body = next(f.body for f in tree.body if getattr(f, 'name', '') == 'claim_unit').copy()
    sync = [s for s in body if ast.unparse(s) in ('fx.rocdl.s_waitcnt(0)', 'fx.gpu.barrier()')]
    body.remove(sync[index])
    assert claim_model(body)['status'] == 'fail'


@pytest.mark.parametrize('old,new,status', [('fx.gpu.barrier()', 'pass', 'fail'),
    ('fx.rocdl.s_waitcnt(0)', 'pass', 'fail'), ('order="release"', 'order="relaxed"', 'incomplete'),
    ('flag_idxs, epoch,', 'flag_idxs, epoch + 1,', 'incomplete'),
    ('memory_fence(order="acquire", scope="sys")', 'pass', 'incomplete'),
    ('fx.gpu.barrier()', 'if thread_index < 256: fx.gpu.barrier()', 'fail')])
def test_push_gather_rejects_weakened_protocol(primus, old, new, status):
    src = subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:primus_turbo/flydsl/mega_attn/a2a_kernel.py'], text=True)
    assert old in src
    result = check_tile(ast.parse(src.replace(old, new, 1)))
    assert result['status'] == status


@pytest.mark.parametrize('omit,reason', [('copy_rows', 'no fresh write before publication'),
                                         ('fx.rocdl.s_waitcnt', 'release without idle permission')])
def test_a2a_producer_obligations(primus, omit, reason):
    path = 'primus_turbo/flydsl/mega_attn/a2a_kernel.py'
    tree = ast.parse(subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:{path}'], text=True))
    push = next(f for f in tree.body if getattr(f, 'name', '') == '_push_unit')
    call, = [n for n in ast.walk(push) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and ast.unparse(n.value.func) == omit]
    call.value = ast.BoolOp(op=ast.And(), values=[ast.Constant(False), call.value])
    result = check_tile(ast.fix_missing_locations(tree))
    assert result['status'] == 'fail' and result['reason'] == reason


def test_real_publisher_signals_before_join(primus):
    src = subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:primus_turbo/flydsl/mega_attn/a2a_kernel.py'], text=True)
    tree = ast.parse(src)
    body = next(f.body for f in tree.body if getattr(f, 'name', '') == '_push_unit')
    assert isinstance(body[-1], ast.If) and ast.unparse(body[-2]) == 'fx.gpu.barrier()'
    body[-2], body[-1] = body[-1], body[-2]
    result = check_tile(tree)
    assert result['status'] == 'fail' and result['reason'] == 'release without idle permission'


def test_epoch_oracle_independent_of_candidate_arithmetic(primus):
    path = 'primus_turbo/flydsl/mega/bf16/dispatch_grouped_gemm_bf16_kernel.py'
    src = subprocess.check_output(['git', '-C', primus, 'show', f'{REV}:{path}'], text=True)
    tree = ast.parse(src.replace(' + fx.Int64(addend)', ' + fx.Int64(1)'))
    fn = next(f for f in ast.walk(tree) if getattr(f, 'name', '') == 'epoch_bump_kernel')
    assert epoch_model(fn, {'addend': 2})['reason'] == 'epoch reference mismatch'
