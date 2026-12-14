"""Shared data contract, masked targets, checkpoint loading and evaluation."""
import hashlib
import json
import random
import time
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

PART1 = Path(__file__).resolve().parents[1] / 'part1'
sys.path.insert(0, str(PART1))
from arithmetic_verifier import verify

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=True))

def read_rows(path):
    with open(path) as f: return [json.loads(line) for line in f if line.strip()]

def data_bundle(cfg):
    data=Path(cfg['data'])
    manifest=json.loads((data/'manifest.json').read_text())
    assert sha(data/'tokenizer.json')==manifest['tokenizer_sha256']
    selection=json.loads(Path(cfg['selection_manifest']).read_text())
    train=read_rows(cfg['selected_train'])
    val=read_rows(cfg['validation_targets'])
    assert sha(cfg['selected_train'])==selection['train_sha256']
    assert sha(cfg['validation_targets'])==selection['validation_targets_sha256']
    assert sha(data/'validation.jsonl')==manifest['splits']['validation']['sha256']
    original_val=read_rows(data/'validation.jsonl')
    assert [(r['id'],r['question'],r['answer']) for r in val]==[(r['id'],r['question'],r['answer']) for r in original_val]
    assert len(train)==cfg['train_size']==10000 and len(val)==2500
    assert not {r['id'] for r in train} & {r['id'] for r in val}
    tok=Tokenizer.from_file(str(data/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    original=Tokenizer.from_file(str(Path(cfg['hw1_data'])/'tokenizer.json'))
    assert tok.get_vocab_size()==16008 and original.get_vocab_size()==16000
    assert all(tok.token_to_id(t)==i for t,i in original.get_vocab().items())
    for r in train+val:
        ids=tok.encode(r['text'],add_special_tokens=False).ids
        pid=tok.encode(r['prompt'],add_special_tokens=False).ids
        assert ids==r['ids'] and ids[:len(pid)]==pid
        assert r['answer_start']==len(pid) and ids[len(pid)]==16002 and ids[-1]==2
        assert len(ids)<=1024 and verify(r['response'],r['answer'])['reward']==1
    probe=random.Random(cfg['seed']+991).sample(train,cfg['train_probe_size'])
    manifest=dict(manifest,selection=selection,code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
                  verifier_sha256=sha(PART1/'arithmetic_verifier.py'))
    return train,val,probe,tok,manifest

def batch(rows, device):
    n = max(len(r['ids']) for r in rows) - 1
    x = torch.full((len(rows), n), 3, dtype=torch.long, device=device)
    y = torch.full_like(x, -100)
    final = torch.zeros_like(x, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids, a = r['ids'], r['answer_start']
        x[i, :len(ids)-1] = torch.tensor(ids[:-1], device=device)
        y[i, a-1:len(ids)-1] = torch.tensor(ids[a:], device=device)
        # Final-answer diagnostic includes whitespace and EOS, excludes </think> itself.
        k = ids.index(16003)
        final[i, k:len(ids)-1] = True
        assert (y[i, :a-1] == -100).all() and y[i, a-1] == 16002 and y[i, len(ids)-2] == 2
    return x, y, final

def expanded_state(state, old_vocab):
    if old_vocab == 16000:
        for name in ['token_embedding.weight', 'head.weight']:
            old = state[name]
            state[name] = torch.cat([old, old.mean(0, keepdim=True).repeat(8, 1)], dim=0)
            assert torch.equal(state[name][:16000], old)
    elif old_vocab != 16008:
        raise ValueError(f'Unexpected vocabulary {old_vocab}')
    return state

def load_model(cfg, checkpoint, device):
    sys.path.insert(0, cfg['hw1_root'])
    from aml.model import GPT, ModelConfig
    from aml.train import load_checkpoint
    ck = load_checkpoint(checkpoint)
    spec = ModelConfig(**ck['config']['model']); old = spec.vocab_size; spec.vocab_size = 16008
    model = GPT(spec)
    model.load_state_dict(expanded_state(ck['model'], old))
    if spec.tie_weights: assert model.head.weight is model.token_embedding.weight
    model.to(device)
    # Keep optimizer/RNG for resume, but release the redundant CPU model copy.
    del ck['model']
    return model, ck

def amp(): return torch.autocast('cuda', dtype=torch.bfloat16)

@torch.no_grad()
def losses(model, rows, device, micro):
    model.eval(); total = count = final_sum = final_count = 0
    for start in range(0, len(rows), micro):
        x, y, final = batch(rows[start:start+micro], device)
        with amp(): z = model(x)[0]
        ce = F.cross_entropy(z.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction='none').view_as(y)
        total += ce.sum().item(); count += (y != -100).sum().item()
        final_sum += ce[final].sum().item(); final_count += final.sum().item()
    return dict(loss=total/count, final_answer_loss=final_sum/final_count,
                reasoning_and_format_loss=(total-final_sum)/(count-final_count), response_tokens=count)

def distribution(values):
    s = sorted(values)
    return dict(n=len(s), min=s[0], mean=sum(s)/len(s), p50=s[round((len(s)-1)*.5)],
                p90=s[round((len(s)-1)*.9)], p95=s[round((len(s)-1)*.95)], max=s[-1])

@torch.no_grad()
def generation(model, rows, tok, cfg, device, base=False, progress_path=None):
    from cached_decode import generate_cached
    assert not base, 'Use frozen Part1 baseline for original base comparisons'
    model.eval(); records={}
    prompts=[r['prompt_ids'] for r in rows]
    order=sorted(range(len(rows)),key=lambda i:len(prompts[i]))
    size=cfg['generation_batch_size']
    assert max(map(len,prompts))+cfg['max_new_tokens']<=model.config.context_length
    for start in range(0,len(order),size):
        indices=order[start:start+size]
        with amp(): outputs=generate_cached(model,[prompts[i] for i in indices],cfg['max_new_tokens'])
        for i,output in zip(indices,outputs):
            r=rows[i];text=tok.decode(output,skip_special_tokens=False)
            records[i]=dict(id=r['id'],question=r['question'],answer=r['answer'],text=text,
                num_operations=r['metadata']['num_operations'],length=len(output),generated_ids=output,
                hit_limit=len(output)==cfg['max_new_tokens'] and output[-1]!=2,**verify(text,r['answer']))
    return {},[records[i] for i in range(len(rows))]

def ppl(model, cfg, documents):
    from aml.data import Corpus
    from aml.metrics import evaluate
    corpus = Corpus(cfg['hw1_data'], model.config.context_length)
    expected = json.loads((Path(cfg['hw1_data'])/'metadata.json').read_text())
    assert sha(Path(cfg['hw1_data'])/'tokenizer.json') == expected['tokenizer_sha256']
    result = evaluate(model, corpus, next(model.parameters()).device, amp, cfg['micro_batch'], documents)
    if documents == 0:
        assert result['tokens'] == expected['splits']['val']['tokens'], 'Incomplete full validation evaluation'
    result.update(documents=documents or expected['splits']['val']['documents'],
                  full_validation=documents == 0, vocab_size=16008,
                  policy='HW1 document-reset evaluation; full 16008-way normalization for both base and SFT',
                  data_metadata_sha256=sha(Path(cfg['hw1_data'])/'metadata.json'))
    return result
