"""EP2 heads→seq: compose two push blocks and one gather block for a full destination tile."""
import ast
from copy import copy
from types import SimpleNamespace as NS

from rocm_kernel_verifier.protocol import check_protocol


def check_tile(tree):
    # One BM=128 tile, one 8-bf16 vector/source/row. Distinct rank heaps, fresh flags.
    region_bytes = (1 << 15) * 8
    bank, flag = 6 * region_bytes + (1 << 16), 5 * region_bytes
    # Canonical resources are disjoint 16-byte vectors, addressed in i32 words. The oracle
    # partitions by source column, independently of the kernel's coords callbacks.
    columns = [[4 * (row * 2 + src) for row in range(128)] for src in range(2)]
    owners, links = {}, {}
    for src, words in enumerate(columns):
        for row, w in enumerate(words):
            owners[w] = [(src, row)]
            links[flag, src, 1, w] = (w, 0)
            if row:
                links['join', w] = (w, 0)
            if w:
                links['fanout', w] = (w, 0)
    tasks, seen = {}, []
    for rank in (0, 1, 2):  # producer on each source, then a gather block on destination 0
        push = rank < 2
        name = '_push_unit' if push else '_gather_unit'
        fn = copy(next(n for n in tree.body if getattr(n, 'name', '') == name))
        fn.decorator_list = []
        program = compile(ast.Module(body=[fn], type_ignores=[]), name, 'exec')
        arrivals = []
        for tid in range(512):
            tasks[rank, tid] = events = []
            touched = set()
            fenced = False
            barriers = 0

            def copy_rows(lane, size, coords, src_res, dst_res, src_cm, dst_cm):
                if (src_cm, dst_cm) != ((0, 19) if push else (19, 0)):
                    events.append(('unsupported cache mode', 0))
                for v in range(lane, size, 512):
                    s, d, valid = coords(v)
                    w = d if push else s
                    if valid and (dst_res if push else src_res) == bank and w in owners:
                        if not push and not fenced:
                            events.append(('missing system acquire', w))
                        events.append(('async_write' if push else 'async_read', w))
                        touched.add(w)
                        seen.append((rank, s, d))

            def drain(value):
                if value != 0:
                    raise ValueError('expected a full waitcnt drain')
                events.extend(('drain', w) for w in sorted(touched))
                touched.clear()

            def barrier():
                nonlocal barriers
                if barriers == 0 and push:
                    for row, w in enumerate(columns[rank]):
                        if row and tid in (0, row):
                            events.append(('take' if tid == 0 else 'give_fresh', ('join', w)))
                if barriers == 0 and not push:
                    for w in owners:
                        if w and tid in (0, w // 4):
                            events.append(('give' if tid == 0 else 'take', ('fanout', w)))
                barriers += 1

            def publish(addr, idx, epoch, *, scope, order):
                for row, w in enumerate(columns[rank]):
                    op = 'give_fresh' if row == tid else 'give'  # other writers handed their vectors to the leader
                    events.append((op if (scope, order) == ('sys', 'release') else 'unsupported store',
                                   (addr, idx, epoch, w)))

            def poll(addr, ids, epoch, *_):
                for idx in ids:
                    for w in columns[idx]:
                        events.append(('take', (addr, idx, epoch, w)))

            def fence(*, order, scope):
                nonlocal fenced
                fenced = barriers > 0 and (order, scope) == ('acquire', 'sys')

            env = dict(fx=NS(Int32=int, Int64=int, T=NS(i64='i64'), rocdl=NS(s_waitcnt=drain), gpu=NS(barrier=barrier)),
                       BM=128, VEC_BF16=8, VEC_I32=4, REGION_BWD_PUSH=5, FLAG_REGION_BYTES=region_bytes,
                       SYS_NT=19, range_constexpr=range, copy_rows=copy_rows, st=publish, memory_fence=fence,
                       ld=lambda table, idx, **kw: table[idx], create_buffer_resource_from_addr=lambda addr, **kw: addr,
                       spin_flags=poll)
            exec(program, env)
            env[name](tid, 0, [0, 1 << 32] if push else 0, bank, [-1], 1, num_ranks=2, rank=rank % 2,
                      seq_chunk=128, widths=(8,), col_offs=(0,), N_r=8, bank_used=4096)
            arrivals.append(barriers)
        if len(set(arrivals)) != 1:
            return dict(status='fail', reason='noncollective barrier participation', block=rank)
    result = check_protocol(tasks, owners, links)
    expected = [(src, row * 4, w) for src, words in enumerate(columns) for row, w in enumerate(words)]
    expected.extend((2, w, w) for w in owners)
    if result['status'] == 'pass' and sorted(seen) != sorted(expected):
        return dict(status='fail', reason='projected vector map differs', actual=seen, expected=expected)
    return result
