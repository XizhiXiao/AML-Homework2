"""Keep all pool targets for future controls, export prompt-only evaluation/RL."""
import hashlib,json,shutil,sys
from pathlib import Path
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'part1'))
from arithmetic_verifier import verify
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,rows):p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
def main():
    raw=HERE/'raw';out=HERE/'data';out.mkdir(exist_ok=True)
    assert not (out/'manifest.json').exists()
    manifest=json.loads((raw/'manifest.json').read_text())
    assert json.loads((raw/'audit.json').read_text())['all_checks_passed']
    shutil.copyfile(HERE.parent/'part1/data/tokenizer.json',out/'tokenizer.json')
    tok=Tokenizer.from_file(str(out/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    report=dict(tokenizer_sha256=sha(out/'tokenizer.json'),raw_manifest_sha256=sha(raw/'manifest.json'),splits={})
    all_targets={};lengths={}
    for split,spec in manifest['splits'].items():
        assert sha(raw/f'{split}.jsonl')==spec['sha256']
        targets=[];prompts=[]
        for line in (raw/f'{split}.jsonl').open():
            r=json.loads(line)
            prompt='<s><|user|>\n'+r['question']+'\n<|assistant|>\n'
            row={k:r[k] for k in ['id','expression','question','answer','metadata']}
            row.update(prompt=prompt,prompt_ids=enc(prompt));prompts.append(dict(row))
            reasoning='\n'.join([r['steps'][0]]+['= '+x for x in r['steps'][1:]])
            response='<think>\n'+reasoning+'\n</think>\n'+r['answer']+'</s>'
            ids=enc(prompt+response);start=len(row['prompt_ids'])
            assert ids[:start]==row['prompt_ids'] and ids[start]==16002 and ids[-1]==2
            assert len(ids)<=1024 and verify(response,r['answer'])['reward']==1
            row.update(reasoning=reasoning,response=response,text=prompt+response,ids=ids,
                       answer_start=start,response_tokens=len(ids)-start,total_tokens=len(ids))
            targets.append(row)
        assert len(targets)==spec['rows']
        dump(out/f'{split}.jsonl',prompts)
        report['splits'][split]=dict(n=len(prompts),sha256=sha(out/f'{split}.jsonl'))
        lengths[split]=dict(max_full=max(r['total_tokens'] for r in targets),
                           max_response=max(r['response_tokens'] for r in targets),
                           mean_full=sum(r['total_tokens'] for r in targets)/len(targets))
        if split in ['train_pool','validation']:
            dump(out/f'{split}_targets.jsonl',targets);all_targets[split]=targets
    selected=[]
    for n in range(1,6):
        pool=[r for r in all_targets['train_pool'] if r['metadata']['num_operations']==n]
        selected.extend(sorted(pool,key=lambda r:hashlib.sha256(('sft10k:v2:20261209:'+r['id']).encode()).hexdigest())[:2000])
    selected.sort(key=lambda r:r['id']);assert len(selected)==10000
    dump(out/'sft_train.jsonl',selected)
    ids={r['id'] for r in selected}
    pool=all_targets['train_pool']
    (out/'pool_membership.jsonl').write_text(''.join(json.dumps(dict(id=r['id'],sft_seen=r['id'] in ids))+'\n' for r in pool))
    selection=dict(seed=20261209,train_n=10000,validation_n=2500,strata={str(n):2000 for n in range(1,6)},
        selection='SHA256 ranking within strata; no model outcome filtering',train_sha256=sha(out/'sft_train.jsonl'),
        validation_targets_sha256=sha(out/'validation_targets.jsonl'),train_ids=sorted(ids),
        note='Validation targets are CE-only; RL will use train_pool.jsonl prompts. Test targets never used for selection.')
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    report['lengths']=lengths;report['truncated']=0
    (out/'manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(train_n=10000,validation_n=2500,lengths=lengths)),flush=True)
if __name__=='__main__':main()
