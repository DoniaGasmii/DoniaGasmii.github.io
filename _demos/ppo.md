---
title: "Policy gradients and PPO"
date: 2026-12-17
description: From REINFORCE to PPO's clipped objective, with one worked example of the clip.
hidden: true
---

*Part of [LLM post-training, the map](/demos/post-training/). Read [RLHF](/demos/rlhf/) first for where the reward comes from.*

## LLMs as RL (the dictionary)

| RL word | LLM meaning |
| --- | --- |
| state $$s_t$$ | the prompt plus the tokens generated so far |
| action $$a_t$$ | the next token |
| policy $$\pi_\theta$$ | the LLM |
| episode | one full answer |
| reward | usually one number at the very end (RM score or right/wrong) |

The goal: maximise expected reward $$J(\theta) = \mathbb{E}_{y \sim \pi_\theta}[R(y)]$$. Problem: we can't backpropagate through sampling. Policy gradients get around it.

## Step 1: REINFORCE (the 1992 classic)

$$\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\Big[ R(y) \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \Big]$$

In plain words: sample an answer, then make every token in it more likely, scaled by how good the answer was. Good answers get pushed up a lot, bad ones a little (or down, if the reward is negative).

It works, but it's **very noisy**. If all rewards are positive, everything gets pushed up and you rely on luck to sort it out.

## Step 2: subtract a baseline (the advantage)

Replace $$R$$ by the **advantage** $$A = R - b$$, where $$b$$ is "what we expected to get":

$$\nabla_\theta J = \mathbb{E}\Big[ A \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \Big]$$

Now better-than-expected answers go up and worse-than-expected ones go down. Subtracting a baseline that doesn't depend on the action keeps the gradient unbiased and cuts the variance a lot. The whole PPO-vs-GRPO story is about **where $$b$$ comes from**:

- **PPO**: a *critic* (value model), a second network trained to predict the expected reward from each state.
- **[GRPO](/demos/grpo/)**: the average reward of several answers to the same prompt. No critic.

## Step 3: PPO (don't step too far)

Policy gradients assume your samples come from the *current* policy. To reuse a batch for several gradient steps, PPO uses the probability ratio between the new policy and the one that generated the samples:

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

and then **clips** it:

$$\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[ \min\big( \rho_t A_t,\; \mathrm{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t \big) \Big]$$

In plain words: move a token's probability in the direction of its advantage, but once it has moved more than $$\epsilon$$ (usually 0.2, so ±20%), stop getting credit for moving it further. It's a cheap version of a trust region.

<h3 class="pink">A tiny worked example of the clip</h3>

With $$\epsilon = 0.2$$:

| Case | ratio $$\rho$$ | advantage $$A$$ | unclipped $$\rho A$$ | clipped | min | gradient? |
| --- | --- | --- | --- | --- | --- | --- |
| good token, pushed a bit | 1.1 | +2 | 2.2 | 2.2 | 2.2 | yes, keep pushing |
| good token, pushed a lot | 1.5 | +2 | 3.0 | 1.2 × 2 = 2.4 | 2.4 | **no**, it's flat |
| bad token, lowered a lot | 0.5 | −2 | −1.0 | 0.8 × (−2) = −1.6 | −1.6 | **no**, enough |
| bad token, *raised* by mistake | 1.5 | −2 | −3.0 | −2.4 | −3.0 | yes, fix it |

The `min` makes it pessimistic: you never get *extra* credit from the clip, but you always pay for moving in the wrong direction.

```python
import torch

def ppo_loss(logp_new, logp_old, advantages, eps=0.2):
    # all tensors: (num_tokens,)
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - eps, 1 + eps) * advantages
    return -torch.min(unclipped, clipped).mean()   # minus: we maximise
```

## The critic, and why people dislike it

PPO for LLMs computes per-token advantages with **GAE** (generalised advantage estimation), using the critic's value predictions $$V(s_t)$$. The critic is usually as big as the policy, has to be trained at the same time, and has to predict how good a half-written answer will be, which is hard when the only reward comes at the end.

So in RLHF with PPO you juggle four networks (policy, reference, reward model, critic) and a long list of hyperparameters. Papers like [The N Implementation Details of RLHF with PPO](https://iclr-blogposts.github.io/2024/blog/the-n-implementation-details-of-rlhf-with-ppo/) exist for a reason. This pain is the motivation for both [DPO](/demos/dpo/) and [GRPO](/demos/grpo/).

## In one sentence

PPO is a policy gradient with a baseline from a critic, plus a clip that stops each update from moving the policy too far.

← back to [the map](/demos/post-training/)