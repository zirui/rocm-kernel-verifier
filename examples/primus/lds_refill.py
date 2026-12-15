"""Calibrate the b_cur0 high-wave read → low-wave refill handoff against #713/#724."""
import ast
import json
import subprocess
import sys

from rocm_kernel_verifier.protocol import check_protocol

CASES = {'713': ('7c9a450c', 'mega/fp8/gemm_mxfp8_tile.py', 'emit_gemm_mxfp8_nt_tile'),
         '724': ('0cec90ff', 'mega/bf16/gemm_bf16_kernel.py', 'dense_mma_pipeline_bf16')}


def check_refill(repo, rev, path, func, persistent=False):
    text = subprocess.check_output(['git', '-C', repo, 'show', f'{rev}:primus_turbo/flydsl/{path}'], text=True)
    return refill_model(ast.parse(text), func, persistent)


def refill_model(tree, func, persistent=False):
    fn = next(n for n in tree.body if getattr(n, 'name', '') == func)
    loop = next(n for n in fn.body if isinstance(n, ast.For) and ast.unparse(n.iter) == 'range_constexpr(K_ITERS - 2)')
    # Common prologue barriers cancel when pairing ordinal barrier arrivals. Only the high
    # waves participate in the extra prologue barrier in the staggered/nonpersistent case.
    pre = [ast.unparse(n).replace('lambda :', 'lambda:') for n in fn.body[:fn.body.index(loop)]]
    if 'emit_if_then(wave_m == 1, lambda: rocdl.s_barrier())' in pre:
        skew = 1
    elif 'if const_expr(persistent is True):\n    rocdl.s_barrier()\nelif WAVE_HI == 1:\n    rocdl.s_barrier()' in pre:
        skew = int(persistent is not True)
    elif 'if const_expr(persistent):\n    rocdl.s_barrier()\nelif WAVE_HI == 1:\n    rocdl.s_barrier()' in pre:
        skew = int(not persistent)
    else:
        return dict(status='incomplete', reason='unknown prologue')
    phase = 0
    reads, drains, joins = [], [], []
    conditions = {'True': True, 'False': False, 'const_expr(persistent is True)': persistent is True,
                  'const_expr(persistent)': persistent, 'const_expr(not half_n)': True}
    work = list(reversed(loop.body))
    fragment = None
    while work:
        stmt = work.pop()
        if isinstance(stmt, ast.If):
            test = ast.unparse(stmt.test)
            if test not in conditions:
                return dict(status='incomplete', reason=f'unmodeled refill condition: {test}')
            work.extend(reversed(stmt.body if conditions[test] else stmt.orelse))
            continue
        if not isinstance(stmt, (ast.Assign, ast.Expr)) or not isinstance(stmt.value, ast.Call):
            return dict(status='incomplete', reason=f'unmodeled refill statement at {stmt.lineno}')
        call = stmt.value
        name, args = ast.unparse(call.func), [ast.unparse(a) for a in call.args]
        if isinstance(stmt, ast.Assign) and fragment in (ast.unparse(t) for t in stmt.targets):
            return dict(status='incomplete', reason='tracked LDS fragment was reassigned')
        if name == 'b_s2r.load' and args == ['b_cur0'] and isinstance(stmt, ast.Assign):
            reads.append((phase, stmt.lineno))
            fragment = ast.unparse(stmt.targets[0])
        elif name in ('_lds_barrier', 'rocdl.s_barrier') and not args and not call.keywords:
            if name == '_lds_barrier' and reads:
                drains.append(phase)
            joins.append(stmt.lineno)
            phase += 1
        elif reads and ((name == 'mfma.call' and args[1:2] == [fragment]) or
                        (name == '_mma' and args[3:4] == [fragment])):
            drains.append(phase)
        elif (name == 'b_load' and args[:2] == ['0', 'b_cur0']) or (name == 'b_g2s.load' and args[:1] == ['b_cur0']):
            break
        elif name not in ('scale_opsel', 'sa_s2r.load', 'a_s2r.load', 'b_s2r.load', 'a_g2s.load',
                          'a_load', 'rocdl.s_setprio', 'rocdl.sched_barrier'):
            return dict(status='incomplete', reason=f'unmodeled refill call: {name}')
    else:
        return dict(status='incomplete', reason='no refill')
    edge = phase - 1 - skew
    if len(reads) != 1 or not reads[0][0] <= edge < len(joins):
        return dict(status='incomplete', reason='unknown phase pairing')
    hi = [('async_read', 'b_cur0')]
    if any(reads[0][0] <= d <= edge for d in drains):
        hi.append(('drain', 'b_cur0'))
    result = check_protocol({'high': hi + [('give', 'barrier')], 'low': [('take', 'barrier'), ('write', 'b_cur0')]},
                            {'b_cur0': ['high']}, {'barrier': ('b_cur0', 0)})
    return dict(result, read_line=reads[0][1], high_barrier=joins[edge], low_barrier=joins[phase-1], refill_line=stmt.lineno)


if __name__ == '__main__':
    for pr, (commit, path, func) in CASES.items():
        for rev, expected in [(commit+'^', 'fail'), (commit, 'pass')]:
            verdict = check_refill(sys.argv[1], rev, path, func)
            print(json.dumps(dict(pr=pr, rev=rev, **verdict)))
            if verdict['status'] != expected:
                raise SystemExit(1)
