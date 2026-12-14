"""Outcome GRPO: group-normalized advantages and sequence-mean clipped surrogate."""
import torch


def group_advantages(rewards, group_size, eps=1e-4):
    grouped = rewards.reshape(-1, group_size)
    centered = grouped - grouped.mean(-1, keepdim=True)
    # Population std; constant-reward groups have exactly zero policy advantage.
    return (centered / (grouped.std(-1, keepdim=True, unbiased=False) + eps)).flatten().detach()


def loss_terms(logp, old_logp, ref_logp, mask, advantages, clip=.2, beta=.01):
    """All probabilities are for the same temperature-scaled distribution.

    Average tokens inside each answer, then sum answers. Caller divides by the
    GLOBAL number of answers. Old/reference probabilities never receive gradients.
    Sampled k3 KL follows DeepSeekMath, Eq. 4; exact KL is logged separately.
    """
    mask = mask.bool()
    lengths = mask.sum(-1).clamp_min(1)
    ratio = (logp - old_logp.detach()).exp()
    a = advantages.detach()[:, None]
    actor = -torch.minimum(ratio*a, ratio.clamp(1-clip, 1+clip)*a)
    delta = ref_logp.detach() - logp
    kl = delta.exp() - delta - 1
    sequence_mean = lambda x: (x.masked_fill(~mask, 0).sum(-1)/lengths).sum()
    return dict(loss=sequence_mean(actor if beta == 0 else actor + beta*kl), actor=sequence_mean(actor),
                sampled_kl=sequence_mean(kl),
                old_kl=sequence_mean((ratio-1)-(logp-old_logp.detach())),
                clip_fraction=sequence_mean((ratio.sub(1).abs()>clip).float()))
