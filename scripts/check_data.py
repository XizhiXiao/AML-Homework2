"""Verify regenerated data against the hashes used by the reported experiments."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]/'HW2/arithmetic/unified_v2'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
expected=json.loads((root/'prepared_metadata/manifest.json').read_text())
for split,spec in expected['splits'].items():
    assert sha(root/'data'/f'{split}.jsonl')==spec['sha256'],split
assert sha(root/'data/tokenizer.json')==expected['tokenizer_sha256']
sft=json.loads((root/'prepared_metadata/selection.json').read_text())
assert sha(root/'data/sft_train.jsonl')==sft['train_sha256']
assert sha(root/'data/validation_targets.jsonl')==sft['validation_targets_sha256']
rl=json.loads((root/'grpo_process/selection.json').read_text())
for split,digest in rl['source_sha256'].items():assert sha(root/'data'/f'{split}.jsonl')==digest
assert len(set(rl['train_ids']))==10000
assert len(set(rl['train_ids'])&set(sft['train_ids']))==2075
print('PASS: exact split/tokenizer/SFT hashes; 10000 RL prompts, overlap 2075')
