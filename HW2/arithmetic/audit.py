"""Independent AST-based integer evaluator and exhaustive corpus audit; no eval()."""
import ast
import collections
import copy
import hashlib
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data_v1'
OP = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}

def parse(s):
    return ast.parse(s, mode='eval').body

def compute(t):
    if isinstance(t, ast.Constant) and type(t.value) is int:
        assert 0 <= t.value <= 200
        return Fraction(t.value)
    assert isinstance(t, ast.BinOp) and type(t.op) in OP, ast.dump(t)
    a, b = compute(t.left), compute(t.right)
    if isinstance(t.op, ast.Add):
        v = a+b
    elif isinstance(t.op, ast.Sub):
        v = a-b
    else:
        assert 2 <= min(a,b) <= 9 and max(a,b) <= 99
        v = a*b
    assert 0 <= v <= 200
    return v

def key(t):
    if isinstance(t, ast.Constant):
        return str(t.value)
    op = OP[type(t.op)]
    if op == '-':
        return f'-({key(t.left)},{key(t.right)})'
    def flatten(n):
        if isinstance(n, ast.BinOp) and type(n.op) is type(t.op):
            return flatten(n.left)+flatten(n.right)
        return [key(n)]
    return op+'('+','.join(sorted(flatten(t.left)+flatten(t.right)))+')'

def one_step_options(t):
    if not isinstance(t, ast.BinOp):
        return []
    if isinstance(t.left, ast.Constant) and isinstance(t.right, ast.Constant):
        return [ast.Constant(value=int(compute(t)))]
    result = []
    for attr in ('left', 'right'):
        for child in one_step_options(getattr(t, attr)):
            cp = copy.deepcopy(t)
            setattr(cp, attr, child)
            result.append(cp)
    return result

def valid_transition(a, b):
    return ast.dump(b) in {ast.dump(x) for x in one_step_options(a)}

def fixtures():
    assert compute(parse('(12+7)*3')) == 57
    assert compute(parse('12+7*3')) == 33
    assert key(parse('(2+3)+4')) == key(parse('4+(3+2)'))
    assert key(parse('9-3')) != key(parse('3-9'))
    assert valid_transition(parse('(8+6)*(9-4)'), parse('14*(9-4)'))
    assert not valid_transition(parse('(8+6)*(9-4)'), parse('70'))
    assert not valid_transition(parse('(8+6)*(9-4)'), parse('13*(9-4)'))

def main():
    fixtures()
    manifest = json.loads((ROOT/'manifest.json').read_text())
    seen = {}
    stats = {}
    for split, spec in manifest['splits'].items():
        p = ROOT / f'{split}.jsonl'
        assert hashlib.sha256(p.read_bytes()).hexdigest() == spec['sha256']
        counts = collections.Counter()
        answer_counts = collections.Counter()
        operator_counts = collections.Counter()
        styles = collections.Counter()
        total_operands = small_operands = traces = 0
        count = 0
        max_answer = 0
        for line in p.open():
            r = json.loads(line)
            tree = parse(r['expression'])
            ans = compute(tree)
            assert ans.denominator == 1 and str(int(ans)) == r['answer']
            k = key(tree)
            assert k not in seen, (split, seen.get(k), r['expression'])
            seen[k] = split
            assert r['id'] == hashlib.sha256(k.encode()).hexdigest()
            ops = collections.Counter(OP[type(x.op)] for x in ast.walk(tree) if isinstance(x, ast.BinOp))
            operands = [x.value for x in ast.walk(tree) if isinstance(x, ast.Constant)]
            assert all(1 <= v <= 99 for v in operands)
            assert dict(ops) == r['metadata']['operator_counts']
            assert sum(ops.values()) == r['metadata']['num_operations']
            if split == 'sft_train':
                steps = [parse(s) for s in r['steps']]
                assert ast.dump(steps[0]) == ast.dump(tree)
                assert len(steps) == sum(ops.values())+1
                assert isinstance(steps[-1], ast.Constant) and steps[-1].value == ans
                for a,b in zip(steps, steps[1:]):
                    assert valid_transition(a,b)
                    assert compute(a) == compute(b) == ans
                    traces += 1
                sol = '\n'.join([r['steps'][0]]+['= '+s for s in r['steps'][1:]])+f'\nAnswer: {int(ans)}'
                assert r['solution'] == sol
                assert r['messages'] == [{'role':'user','content':r['question']}, {'role':'assistant','content':sol}]
            else:
                assert not any(k in r for k in ('messages','solution','steps'))
            count += 1
            counts[sum(ops.values())] += 1
            answer_counts[int(ans)] += 1
            operator_counts.update(ops)
            styles.update([r['metadata']['render_style']])
            total_operands += len(operands)
            small_operands += sum(x <= 20 for x in operands)
            max_answer = max(max_answer, int(ans))
        assert count == spec['rows']
        stats[split] = {'rows':count, 'by_operations':dict(counts), 'operator_counts':dict(operator_counts),
            'styles':dict(styles), 'operand_le20_fraction':small_operands/total_operands,
            'answer_unique_values':len(answer_counts), 'max_answer':max_answer,
            'top_answers':answer_counts.most_common(10), 'answer_histogram':dict(sorted(answer_counts.items())),
            'verified_single_operation_transitions':traces}
        print(split, count, 'PASS', flush=True)
    report = {'all_checks_passed':True,'total_unique':len(seen), 'within_and_cross_split_duplicates':0,
              'equivalence_checked':'parentheses, whitespace, +/* commutativity and associativity; not arbitrary algebraic equivalence',
              'independent_evaluator':'restricted Python AST with exact Fraction arithmetic; no eval',
              'splits':stats}
    (ROOT/'audit.json').write_text(json.dumps(report, indent=2)+'\n')

if __name__ == '__main__':
    main()
