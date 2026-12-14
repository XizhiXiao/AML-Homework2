"""Deterministic integer-expression corpus. Python standard library only."""
import ast
import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20261208
SPLITS = {
    'sft_train': [5000, 25000, 20000],
    'rl_train': [3000, 15000, 12000],
    'validation': [200, 1000, 800],
    'test': [500, 2500, 2000],
    'test_ood': [0, 0, 0, 500, 500],
}

def value(t):
    if isinstance(t, int):
        return t
    op, a, b = t
    x, y = value(a), value(b)
    return {'+': lambda: x+y, '-': lambda: x-y, '*': lambda: x*y}[op]()

def full(t):
    if isinstance(t, int):
        return str(t)
    op, a, b = t
    return f'({full(a)} {op} {full(b)})'

def render(t, compact):
    s = full(t)
    return ast.unparse(ast.parse(s, mode='eval').body) if compact else s

def canonical(t):
    """Normalize associativity AND commutativity of +/*, but not distributivity."""
    if isinstance(t, int):
        return str(t)
    op, a, b = t
    if op == '-':
        return f'-({canonical(a)},{canonical(b)})'
    def gather(n):
        if not isinstance(n, int) and n[0] == op:
            return gather(n[1]) + gather(n[2])
        return [canonical(n)]
    return op + '(' + ','.join(sorted(gather(a)+gather(b))) + ')'

def nodes(t):
    if isinstance(t, int):
        return []
    return [t] + nodes(t[1]) + nodes(t[2])

def leaves(t):
    if isinstance(t, int):
        return [t]
    return leaves(t[1]) + leaves(t[2])

def depth(t):
    return 0 if isinstance(t, int) else 1 + max(depth(t[1]), depth(t[2]))

def reduce_once(t):
    op, a, b = t
    if not isinstance(a, int):
        return (op, reduce_once(a), b)
    if not isinstance(b, int):
        return (op, a, reduce_once(b))
    return value(t)

def candidate(rng, n, basic=False):
    if n == 0:
        return rng.randint(1, 99 if basic or rng.random() > .8 else 20)
    op = rng.choice(['+', '-', '*'])
    left = rng.randrange(n)
    a = candidate(rng, left, basic)
    b = candidate(rng, n-1-left, basic)
    return (op, a, b)

def acceptable(t):
    for op, a, b in nodes(t):
        x, y = value(a), value(b)
        z = value((op, a, b))
        if not 0 <= z <= 200:
            return False
        # Exclude identity / cancellation shortcuts in this initial version.
        if op == '+' and min(x, y) == 0:
            return False
        if op == '-' and (y == 0 or x == y):
            return False
        if op == '*' and (min(x, y) < 2 or min(x, y) > 9 or max(x, y) > 99):
            return False
    return True

def record(t, compact):
    expr = render(t, compact)
    steps = [expr]
    cur = t
    while not isinstance(cur, int):
        cur = reduce_once(cur)
        steps.append(render(cur, compact))
    trace = '\n'.join([steps[0]] + ['= ' + s for s in steps[1:]])
    question = f'Calculate {expr}. Show your steps.'
    solution = trace + f'\nAnswer: {cur}'
    key = canonical(t)
    return {
        'id': hashlib.sha256(key.encode()).hexdigest(),
        'expression': expr, 'question': question, 'answer': str(cur),
        'steps': steps, 'solution': solution,
        'messages': [{'role': 'user', 'content': question},
                     {'role': 'assistant', 'content': solution}],
        'metadata': {'source': 'local_arithmetic_v1', 'num_operations': len(nodes(t)),
                     'depth': depth(t), 'operands': leaves(t),
                     'operator_counts': dict(collections.Counter(x[0] for x in nodes(t))),
                     'max_intermediate': max(value(x) for x in nodes(t)),
                     'render_style': 'minimal_parentheses' if compact else 'fully_parenthesized'},
    }

def main():
    out = ROOT / 'data_v1'
    out.mkdir(exist_ok=True)
    if (out / 'manifest.json').exists():
        raise SystemExit('Existing release: use a new version directory; do not overwrite.')
    rng = random.Random(SEED)
    rows = {s: [] for s in SPLITS}
    seen = set()
    attempts = {}
    for n in range(1, 6):
        quotas = {s: q[n-1] if len(q) >= n else 0 for s, q in SPLITS.items()}
        total = sum(quotas.values())
        pool = []
        tries = 0
        while len(pool) < total:
            tries += 1
            if tries > 20000000:
                raise RuntimeError(f'Insufficient unique pool for n={n}: {len(pool)}')
            t = candidate(rng, n, basic=n == 1)
            if not acceptable(t):
                continue
            key = canonical(t)
            if key in seen:
                continue
            seen.add(key)
            pool.append(record(t, compact=rng.random() < .5))
        rng.shuffle(pool)
        offset = 0
        for s, count in quotas.items():
            rows[s].extend(pool[offset:offset+count])
            offset += count
        attempts[str(n)] = tries
        print(f'operations={n}: unique={total}, attempts={tries}', flush=True)
    manifest = {'version': '1.0', 'seed': SEED, 'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'planned_quotas': SPLITS, 'attempts': attempts, 'splits': {}}
    for s, data in rows.items():
        rng.shuffle(data)
        path = out / f'{s}.jsonl'
        with path.open('w') as f:
            for r in data:
                # RL/evaluation export deliberately omits demonstration answers.
                if s != 'sft_train':
                    r = {k: v for k, v in r.items() if k not in ('steps', 'solution', 'messages')}
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        manifest['splits'][s] = {'rows': len(data), 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

if __name__ == '__main__':
    main()
