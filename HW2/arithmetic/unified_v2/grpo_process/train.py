"""Full-training-split GRPO with fixed rollout logprobs and two replay updates."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

PART2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART2))
from common import amp, generation, load_model, sha, write, ppl
from cached_decode import Decoder
sys.path.insert(0,str(PART2.parent/'part1'))
from arithmetic_verifier import verify
from process_reward import grade
from grpo_core import group_advantages, loss_terms

def pack(prompts, outputs, device):
    sequences = [p+o for p,o in zip(prompts,outputs)]
    width = max(map(len,sequences))-1
    x = torch.full((len(sequences),width),3,dtype=torch.long,device=device)
    target = torch.zeros_like(x)
    mask = torch.zeros_like(x,dtype=torch.bool)
    for i,(prompt,output,seq) in enumerate(zip(prompts,outputs,sequences)):
        x[i,:len(seq)-1] = torch.tensor(seq[:-1],device=device)
        target[i,:len(seq)-1] = torch.tensor(seq[1:],device=device)
        mask[i,len(prompt)-1:len(seq)-1] = True
        assert int(mask[i].sum()) == len(output)
    return x,target,mask

@torch.inference_mode()
def sample(model,prompts,limit,temperature):
    cache=Decoder(model,prompts,max(map(len,prompts))+limit)
    done=torch.zeros(len(prompts),dtype=torch.bool,device=cache.logits.device)
    outputs=[]
    logprobs=[]
    for index in range(limit):
        tokens=torch.multinomial(torch.softmax(cache.logits.float()/temperature,-1),1).squeeze(1)
        tokens=torch.where(done,2,tokens)
        logprobs.append(torch.log_softmax(cache.logits.float()/temperature,-1).gather(-1,tokens[:,None]).squeeze(-1))
        outputs.append(tokens)
        done|=tokens.eq(2)
        if bool(done.all()) or index==limit-1:
            break
        cache.step(tokens)
    rows=torch.stack(outputs,1).tolist()
    outputs=[r[:r.index(2)+1] if 2 in r else r for r in rows]
    logs=torch.stack(logprobs,1).tolist()
    return outputs,[v[:len(o)] for v,o in zip(logs,outputs)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',type=int)
    args=parser.parse_args()
    dist.init_process_group('nccl',timeout=timedelta(minutes=15))
    rank,world=dist.get_rank(),dist.get_world_size()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg=json.loads(Path(args.config).read_text())
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(cfg['seed']+rank)
    random.seed(cfg['seed']+rank)
    assert 1<=world<=cfg['questions_per_step']
    out=Path(args.out)
    if rank==0:
        if args.resume:
            assert (out/'last.pt').exists() and not (out/'COMPLETE').exists()
        else:
            out.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    base=json.loads(Path(cfg['base_config']).read_text())
    selection=json.loads(Path(cfg['selection']).read_text())
    data=Path(base['data'])
    rows={}
    for split in ['train_pool','validation']:
        assert sha(data/f'{split}.jsonl')==selection['source_sha256'][split]
        rows[split]=[json.loads(line) for line in (data/f'{split}.jsonl').read_text().splitlines()]
    trainmap={r['id']:r for r in rows['train_pool']}
    train=[trainmap[i] for i in selection['train_ids']]
    assert len(train)==cfg['train_size'] and len({r['id'] for r in train})==len(train)
    assert not set(trainmap)&{r['id'] for r in rows['validation']}
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(data/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    model,ck=load_model(base,out/'last.pt' if args.resume else cfg['checkpoint'],device)
    reference,refck=load_model(base,cfg['reference_checkpoint'],device)
    assert ck['tokenizer_sha256']==refck['tokenizer_sha256']==sha(data/'tokenizer.json')
    del refck
    reference.eval().requires_grad_(False)
    model.eval()
    assert model.config.dropout==0
    ddp=DistributedDataParallel(model,device_ids=[device.index],broadcast_buffers=False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],betas=(.9,.95),weight_decay=0)
    step,best=0,-1
    best_step,stale=0,0
    updates=0
    stop_reason=None
    fingerprint=dict(process_sha256=sha(Path(__file__).with_name('process_reward.py')),config=cfg,world_size=world,core_sha256=sha(Path(__file__).with_name('grpo_core.py')),common_sha256=sha(PART2/'common.py'),decoder_sha256=sha(PART2/'cached_decode.py'),code_sha256=sha(__file__),verifier_sha256=sha(PART2.parent/'part1/arithmetic_verifier.py'),
                     tokenizer_sha256=sha(data/'tokenizer.json'),checkpoint_sha256=sha(cfg['checkpoint']),
                     reference_sha256=sha(cfg['reference_checkpoint']),selection_sha256=sha(cfg['selection']))
    if args.resume:
        previous=dict(ck['fingerprint'])
        assert previous==fingerprint
        if rank==0: (out/'PAUSED').unlink(missing_ok=True)
        optimizer.load_state_dict(ck['optimizer'])
        step,best=ck['step'],ck['best_correct']
        updates=ck['optimizer_updates']
        best_step,stale=ck['best_step'],ck['stale']
        torch.set_rng_state(ck['rng'][rank]['cpu'])
        torch.cuda.set_rng_state(ck['rng'][rank]['cuda'],device)
        if rank==0:
            history=(out/'metrics.jsonl').read_text()
            (out/f'metrics_before_resume_{time.time_ns()}.jsonl').write_text(history)
            kept=[]
            for line in history.splitlines():
                try: r=json.loads(line)
                except json.JSONDecodeError: continue
                if r['step']<=step and r['kind']!='final': kept.append(line)
            (out/'metrics.jsonl').write_text('\n'.join(kept)+'\n')
    elif rank==0:
        write(out/'config.json',fingerprint)
    del ck
    from aml.train import atomic_save
    def log(record):
        if rank==0:
            record.update(step=step,time=time.time())
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
    def save(name):
        states=[None]*world
        dist.all_gather_object(states,dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device)))
        if rank==0:
            atomic_save(dict(model=model.state_dict(),config=dict(model=asdict(model.config),rl=cfg),
                optimizer=optimizer.state_dict(),optimizer_updates=updates,step=step,best_correct=best,best_step=best_step,stale=stale,rng=states,
                fingerprint=fingerprint,tokenizer_sha256=sha(data/'tokenizer.json')),out/name)
        dist.barrier()
    def evaluate():
        nonlocal best,best_step,stale,stop_reason
        model.eval()
        with torch.inference_mode():
            _,local=generation(model,rows['validation'][rank::world],tok,base,device)
        gathered=[None]*world
        dist.all_gather_object(gathered,local)
        all_rows=[r for shard in gathered for r in shard]
        assert len(all_rows)==2500 and len({r['id'] for r in all_rows})==2500
        score=sum(r['reward'] for r in all_rows)
        def stats(rs):
            return dict(n=len(rs),correct=sum(r['correct'] for r in rs),
                accuracy=sum(r['correct'] for r in rs)/len(rs),
                format_rate=sum(r['format_valid'] for r in rs)/len(rs),
                mean_length=sum(r['length'] for r in rs)/len(rs),hit_limit_rate=sum(r['hit_limit'] for r in rs)/len(rs))
        val_map={r['id']:r for r in rows['validation']}
        process=[grade(r['text'],val_map[r['id']]) for r in all_rows]
        result=dict(full_process_rate=sum(r['complete'] for r in process)/len(process),mean_prefix=sum(r['prefix'] for r in process)/len(process),kind='validation',reward_correct=score,**stats(all_rows),
            by_operations={str(n):stats([r for r in all_rows if r['num_operations']==n]) for n in range(1,6)})
        if rank==0:
            result['hw1_monitor']=ppl(model,base,cfg['monitor_documents'])
            write(out/f'validation_{step}.json',sorted(all_rows,key=lambda r:r['id']))
        log(result)
        if result['format_rate']<cfg['min_format_rate'] or result['hit_limit_rate']>cfg['max_hit_limit_rate']:
            stop_reason='Validation format/length collapse'
        if score>best:
            best=score;best_step=step;stale=0
            save('best.pt')
        else:
            stale+=1
            if stale>=cfg['validation_patience']:stop_reason='No validation reward improvement across configured checks'
    if step==0: evaluate()
    order=list(train);random.Random(cfg['seed']+1).shuffle(order)
    first_order=list(train);random.Random(cfg['seed']).shuffle(first_order)
    assert cfg['steps'] > 0 and cfg['reward_mode'] in ('process', 'outcome')
    for step in range(step+1,cfg['steps']+1):
        started=time.perf_counter()
        steps_per_epoch=(len(train)+cfg['questions_per_step']-1)//cfg['questions_per_step']
        epoch=(step-1)//steps_per_epoch
        offset=((step-1)%steps_per_epoch)*cfg['questions_per_step']
        chosen=(first_order if epoch==0 else order)[offset:offset+cfg['questions_per_step']]
        # Pad rank workloads with masked dummy groups; never count duplicates as training data.
        assert len(chosen)==len({r['id'] for r in chosen})
        real_n=len(chosen)
        per_rank=math.ceil(real_n/world)
        slots=[(chosen[i],True) if i<real_n else (chosen[0],False) for i in range(per_rank*world)]
        local_slots=slots[rank::world]
        local_questions=[r for r,active in local_slots]
        active=torch.tensor([valid for r,valid in local_slots for _ in range(cfg['group_size'])],device=device,dtype=torch.bool)
        batchrows=[r for r in local_questions for _ in range(cfg['group_size'])]
        prompts=[tok.encode(r['prompt'],add_special_tokens=False).ids for r in batchrows]
        outputs=[]; old_rows=[]
        model.eval()
        for start in range(0,len(prompts),cfg['generation_batch']):
            generated,logs=sample(model,prompts[start:start+cfg['generation_batch']],
                                  cfg['max_new_tokens'],cfg['temperature'])
            outputs.extend(generated); old_rows.extend(logs)
        texts=[tok.decode(o,skip_special_tokens=False) for o in outputs]
        checks=[grade(t,r) for t,r in zip(texts,batchrows)]
        reward_key = 'process_reward' if cfg['reward_mode'] == 'process' else 'reward'
        reward=torch.tensor([r[reward_key] for r in checks],dtype=torch.float32,device=device)
        grouped=reward.view(-1,cfg['group_size'])
        advantages=group_advantages(reward,cfg['group_size'],cfg['advantage_epsilon'])*active
        denom=real_n*cfg['group_size']
        # Prepare frozen reference action logprobs, not another trainable value head.
        ref_rows=[]
        with torch.no_grad():
            for start in range(0,len(prompts),cfg['micro_batch']):
                end=start+cfg['micro_batch']
                x,target,mask=pack(prompts[start:end],outputs[start:end],device)
                ref=torch.log_softmax(reference(x)[0].float()/cfg['temperature'],-1)
                rp=ref.gather(-1,target[:,:,None]).squeeze(-1)
                ref_rows.extend([v[m].tolist() for v,m in zip(rp,mask)])
        per_update=[]
        for replay in range(cfg['grpo_updates']):
            optimizer.zero_grad(set_to_none=True)
            totals=torch.zeros(7,device=device)
            initial_error=torch.zeros((),device=device)
            for start in range(0,len(prompts),cfg['micro_batch']):
                end=start+cfg['micro_batch']
                context=nullcontext() if end>=len(prompts) else ddp.no_sync()
                with context:
                    x,target,mask=pack(prompts[start:end],outputs[start:end],device)
                    old=torch.zeros_like(x,dtype=torch.float32)
                    ref_chosen=torch.zeros_like(old)
                    for i,j in enumerate(range(start,min(end,len(prompts)))):
                        old[i,mask[i]]=torch.tensor(old_rows[j],device=device)
                        ref_chosen[i,mask[i]]=torch.tensor(ref_rows[j],device=device)
                    mask=mask & active[start:end,None]
                    logp=torch.log_softmax(ddp(x)[0].float()/cfg['temperature'],-1)
                    chosen_logp=logp.gather(-1,target[:,:,None]).squeeze(-1)
                    if replay==0 and bool(mask.any()):
                        initial_error=torch.maximum(initial_error,(chosen_logp.detach()-old).abs()[mask].max())
                    terms=loss_terms(chosen_logp,old,ref_chosen,mask,advantages[start:end],
                                     cfg['clip_epsilon'],cfg['kl_beta'])
                    (terms['loss']*world/denom).backward()
                    totals[:4]+=torch.stack([terms[k].detach() for k in ['actor','sampled_kl','old_kl','clip_fraction']])
                    # True categorical KL and entropy, token-weighted, before this update.
                    with torch.no_grad():
                        ref=torch.log_softmax(reference(x)[0].float()/cfg['temperature'],-1)
                        totals[4]+=((logp.exp()*(logp-ref)).sum(-1)*mask).sum()
                        totals[5]+=(-(logp.exp()*logp).sum(-1)*mask).sum()
                        totals[6]+=mask.sum()
            dist.all_reduce(initial_error,op=dist.ReduceOp.MAX)
            if replay==0 and initial_error.item()>cfg['max_sampling_logprob_error']:
                raise RuntimeError(f'Cached sampling/full forward logprob mismatch: {initial_error.item()}')
            dist.all_reduce(totals)
            if not bool(torch.isfinite(totals).all()):raise RuntimeError('Nonfinite GRPO statistics')
            # Do not apply an additional replay update if the policy already drifted too far.
            if replay>0 and totals[2].item()/denom>cfg['max_old_kl']:
                optimizer.zero_grad(set_to_none=True)
                break
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
            if not torch.isfinite(norm): raise RuntimeError('Nonfinite gradient')
            optimizer.step(); updates+=1
            per_update.append(dict(actor=totals[0].item()/denom,sampled_kl=totals[1].item()/denom,
                old_kl=totals[2].item()/denom,clip_fraction=totals[3].item()/denom,
                kl=totals[4].item()/totals[6].item(),entropy=totals[5].item()/totals[6].item(),
                grad_norm=float(norm),sampling_logprob_error=float(initial_error)))
        real=active.tolist()
        real_groups=active.view(-1,cfg['group_size'])[:,0]
        rollout=torch.tensor([(reward*active).sum().item(),
            ((grouped.max(1).values>grouped.min(1).values)&real_groups).sum().item(),
            sum(len(o) for o,v in zip(outputs,real) if v),sum(o[-1]!=2 for o,v in zip(outputs,real) if v),
            sum(r['format_valid'] for r,v in zip(checks,real) if v)],device=device)
        dist.all_reduce(rollout)
        stats=per_update[-1]
        log(dict(kind='train',epoch=epoch+1,question_ids=[r['id'] for r in chosen],
            questions=real_n,answers=denom,reward=rollout[0].item()/denom,mixed_fraction=rollout[1].item()/real_n,
            mean_length=rollout[2].item()/denom,hit_limit_rate=rollout[3].item()/denom,
            format_rate=rollout[4].item()/denom,optimizer_updates=updates,replay_updates=len(per_update),
            seconds=time.perf_counter()-started,**stats,update_details=per_update))
        if stats['kl']>cfg['max_reference_kl']:stop_reason='Reference KL exceeded safety threshold'
        if step%cfg['eval_every']==0 or step==cfg['steps'] or stop_reason: evaluate()
        if step%cfg['save_every']==0 or step==cfg['steps']: save('last.pt')
        if stop_reason:
            save('last.pt')
            if rank==0: (out/'EARLY_STOPPED').write_text(stop_reason+'\n')
            break
        if args.stop_after and step>=args.stop_after:
            save('last.pt')
            if rank==0: (out/'PAUSED').write_text('Resume with identical config\n')
            dist.destroy_process_group()
            return
    # Evaluate full HW1 on the validation-selected model, never on the OOD test.
    best_ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(best_ck['model']);del best_ck
    if rank==0:
        hw1=ppl(model,base,0)
        summary=dict(best_step=best_step,best_validation_correct=best,best_validation_accuracy=best/2500,
            last_step=step,optimizer_updates=updates,stop_reason=stop_reason,hw1=hw1)
        write(out/'summary.json',summary);log(dict(kind='final',**summary))
        (out/'PAUSED').unlink(missing_ok=True)
        (out/'COMPLETE').write_text('GRPO and selected-model full HW1 evaluation complete\n')
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__': main()
