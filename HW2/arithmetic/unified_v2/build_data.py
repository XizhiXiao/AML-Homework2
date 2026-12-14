"""Immutable unified pool: sample SFT only after splitting; exact audited traces."""
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import generate as g
import audit as a

SEED = 20261209
QUOTAS = {'train_pool': [8500,10375,10375,10375,10375],
          'validation': [500]*5, 'test': [1000]*5,
          'test_ood': [0]*5+[1000]*3}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    out = HERE/'raw'
    out.mkdir(exist_ok=True)
    assert not (out/'manifest.json').exists(), 'Immutable release already exists'
    rng = random.Random(SEED)
    seen = set()
    rows = {s: [] for s in QUOTAS}
    attempts = {}
    for n in range(1,9):
        quotas = {s:q[n-1] if len(q)>=n else 0 for s,q in QUOTAS.items()}
        need = sum(quotas.values()); pool = []; tries = 0
        if n == 1:
            unique = {g.canonical((op,x,y)):(op,x,y) for op in ['+','-','*']
                      for x in range(1,100) for y in range(1,100) if g.acceptable((op,x,y))}
            trees = list(unique.values()); rng.shuffle(trees)
            assert len(trees) >= need
        while len(pool)<need:
            tries += 1
            assert tries < 20000000, (n,len(pool))
            t = trees[len(pool)] if n==1 else g.candidate(rng,n)
            if not g.acceptable(t): continue
            key = g.canonical(t)
            if key in seen: continue
            seen.add(key)
            r=g.record(t,compact=rng.random()<.5)
            r['metadata']['source']='local_arithmetic_unified_v2'
            pool.append(r)
        rng.shuffle(pool); offset=0
        for s,q in quotas.items():
            rows[s].extend(pool[offset:offset+q]);offset+=q
        attempts[n]=tries
        print('generated',n,need,'attempts',tries,flush=True)
    # All records, including held-out targets, retain solver traces in the raw archive.
    # Runtime evaluation exports will contain questions only, with gold for scoring.
    manifest=dict(version='2.0',seed=SEED,quotas=QUOTAS,attempts=attempts,
                  generator_sha256=sha(__file__),primitive_generator_sha256=sha(g.__file__),splits={})
    for s,rs in rows.items():
        rng.shuffle(rs); p=out/f'{s}.jsonl'
        p.write_text(''.join(json.dumps(r)+'\n' for r in rs))
        manifest['splits'][s]=dict(rows=len(rs),sha256=sha(p))
    # Exhaustive independent AST checks: answers, each reduction, and split leakage.
    a.fixtures(); checked=set(); transitions=0; stats={}
    for s,rs in rows.items():
        counts=collections.Counter()
        for r in rs:
            t=a.parse(r['expression']);k=a.key(t)
            assert k not in checked;checked.add(k)
            assert r['id']==hashlib.sha256(k.encode()).hexdigest()
            assert str(int(a.compute(t)))==r['answer']
            steps=[a.parse(x) for x in r['steps']]
            n=sum(isinstance(x,a.ast.BinOp) for x in a.ast.walk(t))
            assert n==r['metadata']['num_operations'] and len(steps)==n+1
            assert a.ast.dump(steps[0])==a.ast.dump(t)
            assert isinstance(steps[-1],a.ast.Constant) and str(steps[-1].value)==r['answer']
            for x,y in zip(steps,steps[1:]):
                assert a.valid_transition(x,y) and a.compute(x)==a.compute(y)
                transitions+=1
            counts[n]+=1
        assert dict(sorted(counts.items()))=={i+1:q for i,q in enumerate(QUOTAS[s]) if q}
        stats[s]=dict(rows=len(rs),by_operations=dict(counts))
        print('audited',s,len(rs),flush=True)
    # Historical overlap is possible; this is a fresh-base experiment, not continued old SFT.
    old_ids={}
    old=HERE.parent/'data_v1'
    if old.exists():
        for p in old.glob('*.jsonl'):
            old_ids[p.stem]={json.loads(line)['id'] for line in p.open()}
    overlaps={s:{name:len({r['id'] for r in rs}&ids) for name,ids in old_ids.items()} for s,rs in rows.items()}
    (out/'audit.json').write_text(json.dumps(dict(all_checks_passed=True,unique=len(checked),
        verified_transitions=transitions,within_v2_duplicates=0,splits=stats,historical_overlap=overlaps,
        note='Dedup covers associativity/commutativity of +/*, not arbitrary algebraic equivalence. Historical sets must not be mixed into v2 training.'),indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
