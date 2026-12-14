# AML-Homework2

SFT and GRPO for short arithmetic expressions with a 0.2B Transformer. Includes data generation, verifiers, training, and evaluation.

## Setup

Python 3.11+ and a BF16-capable NVIDIA GPU are required for training. Run commands from the repository root.

```bash
pip install -r requirements.txt
```

Set `base_checkpoint` and `hw1_data` in `configs/sft.json`. Supply the original base weights and preprocessed HW1 corpus (tokenizer, metadata, token binaries, and validation document index); these are not included. The configuration checks the original checkpoint hash.

## Data

Training covers 1–5 operations; extrapolation covers 6–8. SFT and RL each use 10,000 questions from a shared 50,000-question pool. Validation/test/extrapolation sizes are 2,500/5,000/3,000.

```bash
python HW2/arithmetic/unified_v2/build_data.py
python HW2/arithmetic/unified_v2/prepare.py
python scripts/check_data.py
```

## Train

```bash
# SFT
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  HW2/arithmetic/unified_v2/train.py --config configs/sft.json --out runs/sft

# GRPO: process reward, no KL
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  HW2/arithmetic/unified_v2/grpo_process/train.py \
  --config configs/process_nokl.json --out runs/process_nokl --stop-after 2379
```

For the KL controls, use `process_kl.json` or `outcome_kl.json` (KL coefficient 0.01), a separate output directory, and `--stop-after 1380`. Use `--nproc_per_node=1` for one GPU. Resume with `--resume`, keeping the configuration and GPU count unchanged. Hardware and sampling differences can affect results.

## Evaluate

```bash
python HW2/arithmetic/unified_v2/base_fewshot_v2/evaluate.py \
  --config configs/sft.json --out runs/base_eval

python HW2/arithmetic/unified_v2/evaluate.py \
  --config configs/sft.json --checkpoint runs/process_nokl/best.pt \
  --out runs/rl_eval --hw1
```

Replace the checkpoint to evaluate SFT. Evaluation reports answer accuracy, process validity, response lengths, and HW1 perplexity. Tests are provided as `test_*.py` alongside the implementation.

Task inspiration: [Reasoning Gym](https://github.com/open-thought/reasoning-gym); algorithms: [PPO](https://arxiv.org/abs/1707.06347) and [DeepSeekMath/GRPO](https://arxiv.org/abs/2402.03300). The generator is locally implemented. AI assisted implementation and editing.
