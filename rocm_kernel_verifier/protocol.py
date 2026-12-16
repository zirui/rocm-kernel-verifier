"""Composition for finite serial tasks, disjoint memory regions and one-shot release/acquire links."""
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter


def check_protocol(tasks, owners, links):
    """owners[region][i] initially holds share i. links[key] carries one (region, i).

    Each task is a fixed list of (op, key). Read needs one share, write needs all.
    give/take are nonblocking release / blocking acquire on an initially empty mailbox;
    use fresh keys per generation, never merely label a reused hardware flag as fresh.
    give_fresh additionally requires a local write since this task last gave any share of the region.
    Async accesses retain permission until ('drain', region). Inputs are model contracts,
    not inferred GPU instructions. Pass is for this model only, assuming eventual progress.
    """
    held = {task: set() for task in tasks}
    for region, team in owners.items():
        if not team or any(t not in tasks for t in team):
            raise ValueError('invalid initial ownership')
        for i, task in enumerate(team):
            held[task].add((region, i))
    tokens = set().union(*held.values())
    if not tasks or not tokens or not set(links.values()) <= tokens:
        raise ValueError('empty model or unknown link payload')

    graph = TopologicalSorter()
    endpoints = defaultdict(dict)
    for task, events in tasks.items():
        pending = {}
        written = set()
        previous_link = None
        rights = held[task]
        counts = defaultdict(int)
        for region, _ in rights:
            counts[region] += 1
        for i, (op, key) in enumerate(events):
            here = (task, i)
            witness = dict(task=task, step=i, op=op, key=key)
            fresh = op == 'give_fresh'
            if fresh:
                op = 'give'
            if op in ('give', 'take'):
                if key not in links or op in endpoints[key]:
                    return dict(status='incomplete', reason_code='invalid_model', reason='not a one-shot link', **witness)
                endpoints[key][op] = here
                if previous_link is not None:
                    graph.add(here, previous_link)
                previous_link = here
                token = links[key]
                region = token[0]
                if op == 'give':
                    if token not in rights or region in pending:
                        return dict(status='fail', reason='release without idle permission', **witness)
                    if fresh and region not in written:
                        return dict(status='fail', reason='no fresh write before publication', **witness)
                    written.discard(region)
                    rights.remove(token)
                    counts[region] -= 1
                else:
                    if token in rights:
                        return dict(status='fail', reason='duplicated permission', **witness)
                    rights.add(token)
                    counts[region] += 1
            elif key in owners and op == 'drain':
                pending.pop(key, None)
            elif key in owners and op in ('read', 'write', 'async_read', 'async_write'):
                write = op.endswith('write')
                if counts[key] < (len(owners[key]) if write else 1):
                    return dict(status='fail', reason='access without permission', **witness)
                if key in pending and (write or pending[key] == 'async_write'):
                    return dict(status='fail', reason='conflicting pending access', **witness)
                if write:
                    written.add(key)
                if op.startswith('async_'):
                    pending[key] = op
            else:
                return dict(status='incomplete', reason_code='unsupported_input', reason='unmodeled effect', **witness)
        if pending:
            return dict(status='fail', reason='task exits with pending access', task=task)
    for key in links:
        pair = endpoints[key]
        if pair.keys() != {'give', 'take'}:
            return dict(status='fail', reason='unmatched transfer', key=key)
        graph.add(pair['take'], pair['give'])
    try:
        graph.prepare()  # Detect cycles; an actual schedule need not be chosen.
    except CycleError as exc:
        return dict(status='fail', reason='cyclic wait', cycle=exc.args[1])
    return dict(status='pass', scope='model', tasks=len(tasks), links=len(links))
