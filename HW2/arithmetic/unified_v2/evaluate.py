"""Evaluate a frozen checkpoint using the final report's post-training protocol."""
import argparse
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from common import distribution, generation, load_model, ppl, read_rows, sha, write
from grpo_process.process_reward import grade

def summarize(rs):
    return dict(n=len(rs), correct=sum(r['correct'] for r in rs),
                accuracy=sum(r['correct'] for r in rs)/len(rs),
                format_rate=sum(r['format_valid'] for r in rs)/len(rs),
                complete_process_rate=sum(r['complete'] for r in rs)/len(rs),
                hit_limit_rate=sum(r['hit_limit'] for r in rs)/len(rs),
                lengths=distribution([r['length'] for r in rs]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--splits',nargs='*',default=['test','test_ood'],choices=['validation','test','test_ood'])
    p.add_argument('--hw1',action='store_true',help='Full document-reset HW1 PPL, shared 16008-way normalization')
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text());data=Path(cfg['data'])
    manifest=json.loads((data/'manifest.json').read_text())
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(cfg['cpu_threads'])
    model,ck=load_model(cfg,args.checkpoint,'cuda');model.eval()
    if 'tokenizer_sha256' in ck: assert ck['tokenizer_sha256']==sha(data/'tokenizer.json')
    del ck
    tok=Tokenizer.from_file(str(data/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    write(out/'provenance.json',dict(checkpoint_sha256=sha(args.checkpoint),config=cfg,script_sha256=sha(__file__)))
    with torch.inference_mode():
        for split in args.splits:
            path=data/(split+'.jsonl');assert sha(path)==manifest['splits'][split]['sha256']
            rows=read_rows(path);_,records=generation(model,rows,tok,cfg,'cuda')
            for row,r in zip(rows,records,strict=True):
                assert row['id']==r['id'];r['complete']=grade(r['text'],row)['complete']
            (out/(split+'_predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))
            levels=sorted({r['num_operations'] for r in records})
            write(out/(split+'.json'),dict(overall=summarize(records),by_operations={n:summarize([r for r in records if r['num_operations']==n]) for n in levels}))
            print(split,summarize(records),flush=True)
        if args.hw1:write(out/'hw1.json',ppl(model,cfg,0))
    (out/'COMPLETE').write_text('Evaluation complete.\n')

if __name__=='__main__':main()
