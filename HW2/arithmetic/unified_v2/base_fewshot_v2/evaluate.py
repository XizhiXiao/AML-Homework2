"""Frozen v2 3-shot test baseline, with the original FineWeb weights and tokenizer."""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root))
from common import sha
from arithmetic_verifier import verify
from cached_decode import generate_cached


def stats(rows):
    lengths = sorted(r['length'] for r in rows)
    return dict(n=len(rows), correct=sum(r['correct'] for r in rows),
                accuracy=statistics.mean(r['correct'] for r in rows),
                parseable=sum(r['answer_parseable'] for r in rows),
                chat_format_valid=sum(r['format_valid'] for r in rows),
                hit_limit=sum(r['hit_limit'] for r in rows),
                mean_length=statistics.mean(lengths), median_length=statistics.median(lengths),
                p95_length=lengths[round(.95*(len(rows)-1))], max_length=max(lengths))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    args=parser.parse_args()
    outdir=Path(args.out);outdir.mkdir(parents=True,exist_ok=False)
    cfg = json.loads(Path(args.config).read_text())
    data = Path(cfg['data'])
    manifest = json.loads((data/'manifest.json').read_text())
    assert sha(data/'test.jsonl') == manifest['splits']['test']['sha256']
    assert sha(data/'train_pool.jsonl') == manifest['splits']['train_pool']['sha256']
    rows = [json.loads(l) for l in (data/'test.jsonl').open()]
    assert len({r['id'] for r in rows}) == len(rows) == 5000
    assert Counter(r['metadata']['num_operations'] for r in rows) == {n:1000 for n in range(1,6)}
    ids = set(json.loads((here/'examples.json').read_text()))
    pool = {json.loads(l)['id'] for l in (data/'train_pool.jsonl').open()}
    assert len(ids)==3 and ids <= pool and not pool.intersection(r['id'] for r in rows)
    checkpoint = cfg['base_checkpoint']
    assert sha(checkpoint) == cfg['base_checkpoint_sha256']
    original = Path(cfg['hw1_data'])/'tokenizer.json'
    assert sha(original) == json.loads((original.parent/'metadata.json').read_text())['tokenizer_sha256']
    tok = Tokenizer.from_file(str(original))
    tok.no_padding()
    tok.no_truncation()
    sys.path.insert(0,cfg['hw1_root'])
    from aml.model import GPT, ModelConfig
    from aml.train import load_checkpoint
    ck = load_checkpoint(checkpoint)
    model = GPT(ModelConfig(**ck['config']['model']))
    assert model.config.vocab_size == tok.get_vocab_size() == 16000
    model.load_state_dict(ck['model'])
    del ck
    torch.cuda.set_per_process_memory_fraction(.28)
    model.cuda().eval()
    template = (here/'prompt.txt').read_text()
    prompts = [tok.encode(template.replace('{question}', r['question']),add_special_tokens=False).ids for r in rows]
    limit, batch = 192, 64
    assert max(map(len,prompts))+limit <= model.config.context_length
    order = sorted(range(len(rows)),key=lambda i:len(prompts[i]))
    records = []
    with (outdir/'predictions.jsonl').open('x') as f, torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,len(order),batch):
            indices = order[start:start+batch]
            outputs = generate_cached(model,[prompts[i] for i in indices],limit,base=True)
            for i, out in zip(indices,outputs,strict=True):
                row = rows[i]
                text = tok.decode(out,skip_special_tokens=False)
                rec = dict(id=row['id'], question=row['question'], gold=row['answer'],
                           operations=row['metadata']['num_operations'], text=text, length=len(out),
                           hit_limit=len(out)==limit and out[-1]!=2, **verify(text,row['answer'],'fewshot'))
                records.append(rec)
                f.write(json.dumps(rec)+'\n')
            f.flush()
            print(len(records),flush=True)
    assert len(records)==len(rows)
    report = dict(overall=stats(records),by_operations={i:stats([r for r in records if r['operations']==i]) for i in range(1,6)},
                  checkpoint=checkpoint,checkpoint_sha256=cfg['base_checkpoint_sha256'],test_sha256=sha(data/'test.jsonl'),
                  tokenizer_sha256=sha(original),prompt_sha256=sha(here/'prompt.txt'),verifier_sha256=sha(root.parent/'part1/arithmetic_verifier.py'),
                  decoding=dict(greedy=True,max_new_tokens=limit,batch=batch,eos=2,precision='BF16'))
    (outdir/'summary.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
