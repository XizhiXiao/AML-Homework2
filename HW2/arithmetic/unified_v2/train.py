"""Multi-GPU, response-token-weighted SFT with distributed validation."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import json
import math
import os
import random
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from common import amp, batch, data_bundle, generation, load_model, losses, ppl, sha, write
from schedule import schedule
from selection import update_selection

parser = argparse.ArgumentParser()
parser.add_argument('--config', required=True)
parser.add_argument('--out', required=True)
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
dist.init_process_group('nccl')
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
cfg = json.loads(Path(args.config).read_text())
assert 1 <= world <= cfg['batch_size']
torch.set_num_threads(cfg['cpu_threads'])
random.seed(cfg['seed'])
torch.manual_seed(cfg['seed'])
torch.cuda.manual_seed_all(cfg['seed'])
train, val, probe, tok, manifest = data_bundle(cfg)
out = Path(args.out)
if rank == 0:
    if args.resume:
        assert (out/'last.pt').exists() and not (out/'COMPLETE').exists()
    else:
        assert sha(cfg['base_checkpoint']) == cfg['base_checkpoint_sha256']
        out.mkdir(parents=True, exist_ok=False)
dist.barrier()
checkpoint = out/'last.pt' if args.resume else Path(cfg['base_checkpoint'])
model, ck = load_model(cfg, checkpoint, device)
ddp = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
optimizer = torch.optim.AdamW([
    dict(params=[p for p in model.parameters() if p.ndim >= 2], weight_decay=cfg['weight_decay']),
    dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.0)
], lr=cfg['learning_rate'], betas=tuple(cfg['betas']))
state = dict(epoch=0, cursor=0, step=0, best_score=[float('-inf'),-1,-1],
             best_loss=float('inf'), best_correct=-1, stale=0, stopped=False)
if args.resume:
    assert ck['config']['sft'] == cfg and ck['data_manifest'] == manifest
    assert len(ck['rng']) == world, 'Resume requires the original GPU count'
    optimizer.load_state_dict(ck['optimizer'])
    state = ck['progress']
    rng = ck['rng'][rank]
    random.setstate(rng['python'])
    torch.set_rng_state(rng['torch'])
    torch.cuda.set_rng_state(rng['cuda'], device)
    if rank == 0:
        history = (out/'metrics.jsonl').read_text()
        (out/f'metrics_before_resume_{time.time_ns()}.jsonl').write_text(history)
        records = []
        for line in history.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get('step',0) <= state['step']:
                records.append(line)
        (out/'metrics.jsonl').write_text('\n'.join(records)+'\n')
elif rank == 0:
    write(out/'config.json', dict(config=cfg, data=manifest, checkpoint_sha256=sha(checkpoint),
          world_size=world, parameters=model.parameter_counts(),
          train_ids=[r['id'] for r in train], validation_ids=[r['id'] for r in val]))
del ck

def log(record):
    if rank == 0:
        record.update(time=time.time(), step=state['step'])
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)

def save(name):
    rng = dict(python=random.getstate(), torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state(device))
    all_rng = [None]*world
    dist.all_gather_object(all_rng, rng)
    if rank == 0:
        from aml.train import atomic_save
        atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
            config=dict(model=asdict(model.config), sft=cfg), progress=dict(state),
            rng=all_rng, data_manifest=manifest,
            tokenizer_sha256=manifest['tokenizer_sha256']), out/name)
    dist.barrier()

def validation_loss():
    local = losses(model, val[rank::world], device, cfg['micro_batch'])
    sums = torch.tensor([local['loss']*local['response_tokens'], local['response_tokens']],
                        dtype=torch.float64, device=device)
    dist.all_reduce(sums)
    return (sums[0]/sums[1]).item()

def assess(tag, rows, base=False):
    _, local = generation(model, rows[rank::world], tok, cfg, device, base)
    gathered = [None]*world
    dist.all_gather_object(gathered, local)
    by_id = {r['id']:r for shard in gathered for r in shard}
    records = [by_id[r['id']] for r in rows]
    assert len(records) == len(rows)
    if rank == 0:
        write(out/(tag+'.json'), records)
    from common import distribution
    def summarize(rs):
        return dict(n=len(rs),correct=sum(r['correct'] for r in rs),
            accuracy=sum(r['correct'] for r in rs)/len(rs),
            format_rate=sum(r['format_valid'] for r in rs)/len(rs),
            parse_rate=sum(r['answer_parseable'] for r in rs)/len(rs),
            valid_correct_rate=sum(r['reward'] for r in rs)/len(rs),
            hit_limit_rate=sum(r['hit_limit'] for r in rs)/len(rs),
            lengths=distribution([r['length'] for r in rs]))
    return dict(**summarize(records),by_operations={str(n):summarize([r for r in records if r['num_operations']==n]) for n in [1,2,3,4,5] if any(r['num_operations']==n for r in records)})

def monitor(documents):
    value = ppl(model, cfg, documents) if rank == 0 else None
    shared = [value]
    dist.broadcast_object_list(shared, src=0)
    return shared[0]

total = math.ceil(len(train)/cfg['batch_size'])*cfg['epochs']
if not args.resume:
    log(dict(kind='baseline', source='Fresh FineWeb base; HW1 PPL only (v2 few-shot task baseline evaluated separately)', hw1=monitor(0)))
log(dict(kind='start', world_size=world, planned_updates=total,
         train_size=len(train), validation_size=len(val)))
for epoch in range(state['epoch'], cfg['epochs']):
    if state['stopped']:
        break
    order = list(train)
    random.Random(cfg['seed']+epoch).shuffle(order)
    for offset in range(state['cursor'], len(order), cfg['batch_size']):
        started = time.perf_counter()
        model.train()
        group = order[offset:offset+cfg['batch_size']]
        # All ranks get the same number of backward calls, including the final partial batch.
        per_rank = math.ceil(len(group)/world)
        local = group[rank*per_rank:(rank+1)*per_rank]
        denom = sum(len(r['ids'])-r['answer_start'] for r in group)
        optimizer.zero_grad(set_to_none=True)
        lr = schedule(state['step'], total, cfg)
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        loss_sum = torch.zeros((), device=device)
        for start in range(0, per_rank, cfg['micro_batch']):
            micro = local[start:start+cfg['micro_batch']]
            valid = bool(micro)
            if not valid:
                micro = group[:1]
            final_micro = start+cfg['micro_batch'] >= per_rank
            with nullcontext() if final_micro else ddp.no_sync():
                x,y,_ = batch(micro, device)
                with amp():
                    z = ddp(x)[0]
                ce = F.cross_entropy(z.float().flatten(0,1), y.flatten(),
                                     ignore_index=-100, reduction='sum')
                weighted = ce*(world/denom)*(1 if valid else 0)
                weighted.backward()
                if valid:
                    loss_sum += ce.detach()/denom
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        dist.all_reduce(loss_sum)
        if not torch.isfinite(grad) or not torch.isfinite(loss_sum):
            raise RuntimeError('Nonfinite loss or gradient')
        optimizer.step()
        state.update(step=state['step']+1, epoch=epoch, cursor=offset+len(group))
        log(dict(kind='train', epoch=epoch+1, loss=loss_sum.item(), lr=lr,
                 grad_norm=float(grad), seconds=time.perf_counter()-started))
        if state['step'] % cfg['validation_loss_every'] == 0:
            log(dict(kind='validation_loss', loss=validation_loss()))
        if state['step'] % cfg['save_every'] == 0:
            save('last.pt')
        halfway = offset < len(order)//2 <= offset+len(group)
        end_epoch = offset+len(group) >= len(order)
        if halfway or end_epoch:
            fraction = epoch+min(state['cursor'],len(order))/len(order)
            tag = f'step{state["step"]}'
            score = dict(loss=validation_loss(), **assess(tag+'_validation', val))
            score['train_probe'] = assess(tag+'_train', probe)
            score['hw1_monitor'] = monitor(cfg['monitor_documents'])
            log(dict(kind='assessment', epoch=epoch+1,epoch_fraction=fraction, **score))
            improved = update_selection(state, score, cfg, epoch)
            if improved:
                state.update(selected_step=state['step'], selected_epoch_fraction=fraction)
            if end_epoch:
                state.update(epoch=epoch+1,cursor=0)
            if improved:
                save('best.pt')
            save('last.pt')
            if state['stopped']:
                log(dict(kind='early_stop',epoch_fraction=fraction,reason='Two half-epoch checks without meaningful validation CE improvement'))
                break
# Final evaluation uses the selected checkpoint, including full original HW1 validation.
best = torch.load(out/'best.pt', map_location='cpu', weights_only=False)
model.load_state_dict(best['model'])
result = dict(selected_step=best['progress']['step'], selected_epoch_fraction=best['progress']['selected_epoch_fraction'], loss=validation_loss(), **assess('selected_validation', val))
del best
result['train_probe'] = assess('selected_train', probe)
result['hw1'] = monitor(0)
log(dict(kind='final', **result))
if rank == 0:
    write(out/'summary.json', result)
    write(out/'training_summary.json', state)
    (out/'COMPLETE').write_text('Training and final evaluation complete\n')
dist.barrier()
dist.destroy_process_group()
