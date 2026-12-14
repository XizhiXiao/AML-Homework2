"""Checks shifted assistant-only labels, padding, and final-answer boundaries."""
import json
from pathlib import Path
import torch
from common import batch, expanded_state

rows=[json.loads(s) for s in (Path(__file__).parent/'data/sft_train.jsonl').read_text().splitlines()]
rows=[min(rows,key=lambda r:len(r['ids'])),max(rows,key=lambda r:len(r['ids']))]
x,y,final=batch(rows,torch.device('cpu'))
for i,r in enumerate(rows):
    a=r['answer_start'];ids=r['ids']
    assert (y[i,:a-1]==-100).all()
    assert y[i,a-1:len(ids)-1].tolist()==ids[a:]
    assert (y[i,len(ids)-1:]==-100).all()
    assert y[i,a-1]==16002 and y[i,len(ids)-2]==2
    assert int((y[i]!=-100).sum())==len(ids)-a
    assert not final[i,:ids.index(16003)].any()
old=torch.arange(16000*2,dtype=torch.float32).reshape(16000,2)
state=expanded_state({'token_embedding.weight':old.clone(),'head.weight':old.clone()},16000)
assert torch.equal(state['token_embedding.weight'][:16000],old)
assert torch.equal(state['token_embedding.weight'][16000:],old.mean(0,keepdim=True).repeat(8,1))
print('PASS: shifted labels, prompt masking, padding masking, EOS supervision, mean-initialized vocabulary extension')
