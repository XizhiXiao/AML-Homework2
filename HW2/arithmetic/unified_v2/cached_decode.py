"""Batched inference for the existing HW1 GPT; no changes to model parameters."""
import torch
import torch.nn.functional as F

class Decoder:
    def __init__(self, model, prompts, capacity):
        assert not model.training
        self.model = model
        device = next(model.parameters()).device
        self.lengths = torch.tensor([len(p) for p in prompts], device=device)
        self.b = len(prompts); self.width = max(map(len,prompts)); self.capacity = capacity
        assert capacity <= model.config.context_length
        ids = torch.full((self.b,self.width),3,dtype=torch.long,device=device)
        for i,p in enumerate(prompts):ids[i,:len(p)]=torch.tensor(p,device=device)
        self.cache=[];self.rows=torch.arange(self.b,device=device)
        x=model.token_embedding(ids)+model.position_embedding(torch.arange(self.width,device=device))
        for block in model.blocks:
            att=block.attn; h=att.heads; d=att.head_dim
            q,k,v=[z.reshape(self.b,self.width,h,d).transpose(1,2) for z in att.qkv(block.ln1(x)).chunk(3,-1)]
            kc=torch.zeros(self.b,h,capacity,d,device=device,dtype=k.dtype);vc=torch.zeros_like(kc)
            kc[:,:,:self.width]=k;vc[:,:,:self.width]=v;self.cache.append((kc,vc))
            # Right-padded positions occur after real prompts; causality hides them from real queries.
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0)
            x=x+att.proj(y.transpose(1,2).contiguous().reshape(self.b,self.width,h*d))
            x=x+block.ff(block.ln2(x))
        self.logits=model.head(model.final_norm(x[self.rows,self.lengths-1]))
        self.positions=self.lengths.clone()
        self.key_positions=torch.arange(capacity,device=device)

    def step(self, tokens):
        model=self.model;pos=self.positions
        x=model.token_embedding(tokens[:,None])+model.position_embedding(pos[:,None])
        width=self.width+1
        valid=self.key_positions[:width][None,:]<=pos[:,None]
        for block,(kc,vc) in zip(model.blocks,self.cache):
            att=block.attn;h=att.heads;d=att.head_dim
            q,k,v=[z.reshape(self.b,1,h,d).transpose(1,2) for z in att.qkv(block.ln1(x)).chunk(3,-1)]
            kc[self.rows,:,pos,:]=k[:,:,0,:];vc[self.rows,:,pos,:]=v[:,:,0,:]
            y=F.scaled_dot_product_attention(q,kc[:,:,:width],vc[:,:,:width],attn_mask=valid[:,None,None,:],dropout_p=0)
            x=x+att.proj(y.transpose(1,2).contiguous().reshape(self.b,1,h*d))
            x=x+block.ff(block.ln2(x))
        self.positions+=1;self.width=width
        self.logits=model.head(model.final_norm(x[:,0]))
        return self.logits

@torch.inference_mode()
def generate_cached(model,prompts,limit,base=False,eos=2):
    if limit<=0:return [[] for _ in prompts]
    decoder=Decoder(model,prompts,max(map(len,prompts))+limit)
    logits=decoder.logits;device=logits.device
    output=torch.full((len(prompts),limit),eos,dtype=torch.long,device=device)
    done=torch.zeros(len(prompts),dtype=torch.bool,device=device)
    for step in range(limit):
        nxt=logits[:,:16000].argmax(-1) if base else logits.argmax(-1)
        nxt=torch.where(done,eos,nxt);output[:,step]=nxt;done|=nxt.eq(eos)
        if bool(done.all()) or step==limit-1:break
        logits=decoder.step(nxt)
    result=[]
    for row in output[:,:step+1].tolist():
        result.append(row[:row.index(eos)+1] if eos in row else row)
    return result
