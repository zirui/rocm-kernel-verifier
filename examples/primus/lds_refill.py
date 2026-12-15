"""Calibrate the b_cur0 high-wave read → low-wave refill handoff against #713/#724."""
import ast
import json
import subprocess
import sys

from rocm_kernel_verifier.protocol import check_protocol

CASES = {'713': ('7c9a450c', 'fp8/gemm_mxfp8_tile.py', 'emit_gemm_mxfp8_nt_tile'),
         '724': ('0cec90ff', 'bf16/gemm_bf16_kernel.py', 'dense_mma_pipeline_bf16')}


def check_refill(repo, rev, path, func, persistent=False):
    text = subprocess.check_output(['git', '-C', repo, 'show', f'{rev}:primus_turbo/flydsl/mega/{path}'], text=True)
    fn = next(n for n in ast.parse(text).body if getattr(n, 'name', '') == func)
    loop = next(n for n in fn.body if isinstance(n, ast.For) and ast.unparse(n.iter) == 'range_constexpr(K_ITERS - 2)')
    # Common prologue barriers cancel when pairing ordinal barrier arrivals. Only the high
    # waves participate in the extra prologue barrier in the staggered/nonpersistent case.
    pre = ast.unparse(ast.Module(body=fn.body[:fn.body.index(loop)], type_ignores=[]))
    if 'emit_if_then(wave_m == 1, lambda: rocdl.s_barrier())' in pre.replace('lambda :', 'lambda:'):
        skew = 1
    elif 'elif WAVE_HI == 1:\n    rocdl.s_barrier()' in pre:
        skew = int(not persistent)
    else:
        return dict(status='incomplete', reason='unknown prologue')
    phase = 0
    reads, drains, joins = [], [], []
    for stmt in loop.body:
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == 'const_expr(persistent is True)':
            stmt, = stmt.body if persistent else stmt.orelse
        code = ast.unparse(stmt)
        if ' = b_s2r.load(b_cur0)' in code:
            reads.append((phase, stmt.lineno))
        elif code in ('_lds_barrier()', 'rocdl.s_barrier()'):
            if code.startswith('_lds'):
                drains.append(phase)
            joins.append(stmt.lineno)
            phase += 1
        elif ('mfma.call(' in code and 'b0f,' in code) or ('_mma(' in code and 'b0_frag)' in code):
            drains.append(phase)  # consuming the fragment depends on this wave's ds_read
        elif code.startswith(('b_load(0, b_cur0,', 'b_g2s.load(b_cur0,')):
            break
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
