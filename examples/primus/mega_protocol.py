"""CPU protocol scan. Read immutable Python sources from a trusted local Primus Git checkout."""
import ast
import json
import subprocess
import sys
from types import SimpleNamespace

from examples.primus.a2a_protocol import check_tile
from examples.primus.lds_refill import CASES, check_refill
from examples.primus.mega_combine_link import combine_link
from rocm_kernel_verifier.protocol import check_protocol

REV = 'c64aea793f2cfcaed1bd2d43b4bc3c5afc757be0'
COMMON = 'primus_turbo/flydsl/fused_collective_gemm/common.py'


def claim_model(body, waves=8):
    """Repeated calls to claim_unit on one physical LDS slot, one task per wave."""
    tasks = {w: [] for w in range(waves)}
    links = {}
    for wave, events in tasks.items():
        for generation in range(2):
            barrier = 0
            for stmt in body:
                code = ast.unparse(stmt)
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue
                if code == ('if thread_index == fx.Int32(0):\n'
                            "    claimed = atomic_add(state_base, fx.Int32(counter), fx.Int64(1), scope='agent')\n"
                            '    st_lds(claim_slot, 0, cast(claimed, fx.T.i32))'):
                    if wave == 0:
                        events.append(('async_write', 'slot'))
                elif code == 'unit = _readfirstlane_i32(ld_lds(claim_slot, 0))':
                    events.append(('async_read', 'slot'))
                elif code == 'fx.rocdl.s_waitcnt(0)':
                    events.append(('drain', 'slot'))
                elif code == 'fx.gpu.barrier()' and barrier < 2:
                    # Barrier 0 publishes one read share per wave; barrier 1 returns each share.
                    for reader in range(1, waves):
                        key = (generation, barrier, reader)
                        links[key] = ('slot', reader)
                        if wave in (0, reader):
                            events.append(('give' if (wave == 0) == (barrier == 0) else 'take', key))
                    barrier += 1
                elif code != 'return unit' or stmt is not body[-1]:
                    return dict(status='incomplete', reason=f'unmodeled claim statement: {code}')
    return check_protocol(tasks, {'slot': [0] * waves}, links)


def epoch_model(fn, increments):
    """One 512-thread block, two same-stream launches, initially zero, disjoint i64 tensors."""
    args = [a.arg for a in fn.args.args]
    storage = {a: [0] * (1 if i == 0 else 2) for i, a in enumerate(args)}
    owners = {(a, i): [0] for a, cells in storage.items() for i in range(len(cells))}
    # Interpret the actual pinned kernel body on CPU. Only these DSL primitives have semantics here.
    fx = SimpleNamespace(Int32=int, Int64=int, T=SimpleNamespace(i32='i32', i64='i64'), thread_idx=SimpleNamespace())
    def load(a, i, *, vec_width, dtype):
        if vec_width != 1 or dtype != 'i64' or not 0 <= i < len(storage[a]):
            raise ValueError('unsupported load')
        events.append(('read', (a, i)))
        return storage[a][i]

    def store(value, a, i):
        if not 0 <= i < len(storage[a]):
            raise ValueError('unsupported store')
        events.append(('write', (a, i)))
        storage[a][i] = value

    env = dict(__builtins__={}, fx=fx, create_buffer_resource=lambda a, *, max_size: a,
               cast=lambda val, dtype: val, buffer_load=load, buffer_store=store, **increments)
    program = compile(ast.Module(body=fn.body, type_ignores=[]), fn.name, 'exec')
    for parity in (1, 0):
        tasks = {}
        for lane in range(512):
            fx.thread_idx.x = lane
            tasks[lane] = events = []
            exec(program, env, dict(zip(args, args)))
        verdict = check_protocol(tasks, owners, {})
        if verdict['status'] != 'pass':
            return verdict
        expected = [[parity]] + [[0 if parity else value, value] for value in increments.values()]
        if list(storage.values()) != expected:
            return dict(status='fail', reason='epoch reference mismatch', expected=expected, actual=storage)
    return dict(status='pass', scope='epoch body, two launches')


def scan(repo):
    def source(path):
        return subprocess.check_output(['git', '-C', repo, 'show', f'{REV}:{path}'], text=True)

    helper = next(n for n in ast.parse(source(COMMON)).body if getattr(n, 'name', '') == 'claim_unit')
    claim = claim_model(helper.body)
    paths = subprocess.check_output(['git', '-C', repo, 'ls-tree', '-r', '--name-only', REV, 'primus_turbo'], text=True)
    for path in paths.splitlines():
        if not path.endswith('.py') or not ('mega' in path or '/fused_collective_gemm/' in path):
            continue
        tree = ast.parse(source(path))
        uses_claim = any(isinstance(n, ast.ImportFrom) and n.module == 'primus_turbo.flydsl.fused_collective_gemm.common'
                         and any(a.name == 'claim_unit' for a in n.names) for n in tree.body)
        calls_claim = any(isinstance(n, ast.Call) and ast.unparse(n.func) == 'claim_unit' for n in ast.walk(tree))
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for dec in fn.decorator_list:
                if isinstance(dec, ast.Call) and ast.unparse(dec.func) == 'flyc.kernel':
                    value = next(k.value for k in dec.keywords if k.arg == 'name')
                    name = value.value if isinstance(value, ast.Constant) else ast.unparse(value)
                elif ast.unparse(dec) == 'triton.jit' and fn.name != '_tile_rows_valid':
                    name = fn.name
                else:
                    continue
                result = dict(source=path, kernel=name, status='incomplete', reason='unmodeled kernel effects')
                if fn.name == 'epoch_bump_kernel':
                    inc = (dict(addend=2) if 'bf16_dispatch' in name else dict(add_dispatch=2, add_ps=1)
                           if 'fp8_dispatch' in name else dict(add_combine=2 if 'bf16' in name else 1, add_reduce=1))
                    result = dict(source=path, kernel=name, **epoch_model(fn, inc))
                if name in ('dispatch_grouped_gemm_kernel', 'grouped_gemm_combine_kernel',
                            'dispatch_grouped_gemm_mxfp8_kernel', 'mega_fp8_grouped_gemm_combine_kernel'):
                    _, tile, func = CASES['724' if '/bf16/' in path else '713']
                    result['nt_b0_refill'] = check_refill(repo, REV, tile, func)
                if name == 'grouped_gemm_combine_kernel':
                    helpers = ast.parse(source('primus_turbo/flydsl/mega/bf16/ep_intranode.py'))
                    result['quiescent_top1_push_reduce'] = combine_link(helpers, quiescent=True)
                if uses_claim and calls_claim:
                    result['file_claim_subprotocol'] = claim
                if name == "f'ulysses_a2a_{direction}_kernel'":
                    yield dict(result, kernel='ulysses_a2a_seq_to_heads_kernel')
                    result.update(kernel='ulysses_a2a_heads_to_seq_kernel', push_gather_tile=check_tile(tree))
                yield result


if __name__ == '__main__':
    statuses = set()
    for row in scan(sys.argv[1]):
        print(json.dumps(row))
        statuses.add(row['status'])
        statuses.update(report['status'] for report in row.values() if isinstance(report, dict))
    raise SystemExit(1 if 'fail' in statuses else 0 if statuses == {'pass'} else 2)
