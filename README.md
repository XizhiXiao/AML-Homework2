# AML-Homework2

短算术表达式任务的基础实现：数据生成与验证、SFT、GRPO、模型评测。只包含运行所需代码和配置，不含报告、训练日志、模型权重或个人服务器路径。

## 环境

Python 3.11+、PyTorch 2.2+。训练和生成评测需要支持 BF16 的 NVIDIA GPU；数据生成和验证器测试可在 CPU 上运行。所有命令在仓库根目录执行。

```bash
pip install -r requirements.txt
```

在 `configs/sft.json` 中设置 `base_checkpoint` 和 `hw1_data`：前者是已有基模，后者是 HW1 预处理的语料目录（含 tokenizer、metadata、train.bin、val.bin 和 val_documents.jsonl）。这些路径是仓库内的通用占位路径，不对应个人机器。复现原实验需使用相同基模、tokenizer 和 HW1 语料；基模 SHA-256 已写入配置。替换基模时需要同步修改校验值，结果不再是原实验的严格复现。RL 配置中的初始模型和参考模型默认均为 `runs/sft/best.pt`。

## 数据

本地程序生成含 `+`、`-`、`*` 的表达式，并独立验证答案与逐步化简。训练池 50,000 题，SFT/RL 各取 10,000 题；验证集 2,500、测试集 5,000、外推集 3,000。训练覆盖 1–5 次运算，外推覆盖 6–8 次。

```bash
python HW2/arithmetic/unified_v2/build_data.py
python HW2/arithmetic/unified_v2/prepare.py
python scripts/check_data.py
```

保留的 JSON 文件用于训练配置、tokenizer、子集 ID 和数据哈希检查。生成数据不入库，构建脚本拒绝覆盖已有 manifest。

## 训练

```bash
# SFT：仅对助手回答计算 loss，3 轮，学习率 3e-5，全局 batch 32
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  HW2/arithmetic/unified_v2/train.py --config configs/sft.json --out runs/sft

# GRPO：每批最多 64 题 × 16 回答，最多两次更新
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  HW2/arithmetic/unified_v2/grpo_process/train.py \
  --config configs/process_nokl.json --out runs/process_nokl --stop-after 2379
```

| 配置 | 奖励 | KL 系数 |
|---|---|---:|
| `process_nokl.json` | 过程 | 0 |
| `process_kl.json` | 过程 | 0.01 |
| `outcome_kl.json` | 结果 | 0.01 |

原实验主运行在 2,379 批停止，两项 KL 对照在 1,380 批停止。运行对照时替换配置和输出目录，并使用 `--stop-after 1380`；最佳模型按验证集选择。发布代码合并了历史续训脚本，保留奖励、loss 和题目顺序，但不同硬件、GPU 数量及随机采样不保证逐位重现结果。

过程奖励检查正确答案和合法化简前缀；结果奖励为格式合法且答案正确时 1，否则 0。单卡使用 `--nproc_per_node=1`。RL 可用 `--stop-after N` 保存并暂停，之后用相同配置、代码和 GPU 数量加 `--resume` 续训。

## 评测与测试

```bash
# 原基模：固定 few-shot prompt
CUDA_VISIBLE_DEVICES=0 python HW2/arithmetic/unified_v2/base_fewshot_v2/evaluate.py \
  --config configs/sft.json --out runs/base_eval

# SFT/RL：测试、外推、完整 HW1 困惑度；替换 checkpoint 即可
CUDA_VISIBLE_DEVICES=0 python HW2/arithmetic/unified_v2/evaluate.py \
  --config configs/sft.json --checkpoint runs/process_nokl/best.pt \
  --out runs/rl_eval --hw1

python HW2/arithmetic/part1/test_verifier.py
python HW2/arithmetic/unified_v2/test_masking.py
python HW2/arithmetic/unified_v2/grpo_process/test_grpo_core.py
python HW2/arithmetic/unified_v2/grpo_process/test_process_reward.py
```

`HW1/aml/` 为模型与加载/评测依赖，`HW2/arithmetic/` 为任务与训练代码。任务设计参考 [Reasoning Gym](https://github.com/open-thought/reasoning-gym)，生成器为本项目实现；算法参考 [PPO](https://arxiv.org/abs/1707.06347) 和 [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)。AI 辅助代码实现与整理。
