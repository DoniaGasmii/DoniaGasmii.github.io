---
title: "GRPO: PPO without the critic"
date: 2026-12-17
description: Sample a group, grade on a curve. Worked examples, code, and the two famous bug reports (Dr. GRPO, DAPO).
hidden: true
---

*Part of [LLM post-training, the map](/demos/post-training/). Read [PPO](/demos/ppo/) first: GRPO is PPO with one piece swapped.*

## The idea: grade on a curve

PPO needs a critic to know what reward to *expect*, so it can tell good answers from lucky ones. **GRPO** (Group Relative Policy Optimization, from [DeepSeekMath](https://arxiv.org/abs/2402.03300), 2024) asks a simpler question: *how did this answer do compared to its siblings?*

For each prompt:

1. Sample a **group** of $$G$$ answers from the current model (say $$G = 8$$ or 16).
2. Score each one: $$r_1, \dots, r_G$$ (often just 1 = correct, 0 = wrong).
3. The advantage of answer $$i$$ is its **z-score inside the group**:

$$\hat{A}_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}$$

Every token of answer $$i$$ gets the same advantage $$\hat{A}_i$$. Then it's the PPO clipped objective as usual. No critic, no GAE.

It's exactly how a teacher grades on a curve: you're not judged on your absolute score, but on how you did compared to the class who took the same exam.

<h3 class="pink">Tiny worked examples</h3>

Four answers ($$G = 4$$) to one maths question, reward 1 if correct:

| Rewards | mean / std | Advantages | What happens |
| --- | --- | --- | --- |
| `1 0 1 0` | 0.5 / 0.5 | +1, −1, +1, −1 | correct ones up, wrong ones down |
| `1 0 0 0` | 0.25 / 0.43 | **+1.73**, −0.58 ×3 | the rare success gets a big push |
| `1 1 1 0` | 0.75 / 0.43 | +0.58 ×3, **−1.73** | the rare failure gets a big push down |
| `1 1 1 1` | 1 / 0 | 0, 0, 0, 0 | **nothing to learn** (too easy) |
| `0 0 0 0` | 0 / 0 | 0, 0, 0, 0 | **nothing to learn** (too hard) |

The last two rows matter a lot in practice: a question the model always gets right or always gets wrong gives zero gradient. The useful questions are the ones it gets right *sometimes*. (This is why people filter or curate the prompt set by difficulty.)

## The full objective

From DeepSeekMath, with $$o_i$$ the $$i$$-th answer and $$\rho_{i,t}$$ the PPO ratio for its token $$t$$:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Big[ \min\big(\rho_{i,t}\hat{A}_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta\, \mathbb{D}_{\text{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big] \Big]$$

Two differences from RLHF-style PPO:

- The **KL is in the loss**, not folded into the reward. They estimate it per token with the "k3" estimator, which is always positive: $$\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$$.
- The $$\frac{1}{\lvert o_i \rvert}$$ averages over each answer's length. Remember this one, it comes back as a bug.

```python
import torch

def grpo_advantages(rewards, eps=1e-6):
    # rewards: (num_prompts, G)
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)
    return (rewards - mean) / (std + eps)          # (num_prompts, G)

def grpo_loss(logp_new, logp_old, logp_ref, adv, mask, clip=0.2, beta=0.04):
    # logp_*: (B, T) token log-probs; adv: (B,) one value per answer
    # mask: (B, T) = 1 on answer tokens, 0 on prompt/padding
    ratio = torch.exp(logp_new - logp_old)
    adv = adv[:, None]                              # same advantage for every token
    pg = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    log_r = logp_ref - logp_new
    kl = torch.exp(log_r) - log_r - 1               # k3 estimator, always >= 0
    per_token = pg - beta * kl
    per_answer = (per_token * mask).sum(1) / mask.sum(1)   # the 1/|o_i| average
    return -per_answer.mean()
```

(Small print: `torch.std` uses the unbiased estimator, so your numbers will differ slightly from the table, which uses the population std. Nobody agrees on this one either.)

## Why it took over

- **Memory**: no critic, so roughly one fewer LLM-sized network to store and train.
- **Fits verifiable rewards**: the reward arrives once, at the end, so a per-token critic has little to learn from anyway. A group baseline is simpler and works.
- **It worked publicly**: DeepSeekMath, then [DeepSeek-R1](/demos/deepseek-r1/). After R1, everyone tried it.

## The bug reports (2025)

GRPO's normalisations looked harmless. Two papers argued they aren't.

**[Dr. GRPO](https://arxiv.org/abs/2503.20783)** ("Understanding R1-Zero-Like Training", Liu et al.) found two biases:

- **Length bias.** Dividing by $$\lvert o_i \rvert$$ means a wrong answer's penalty is spread over all its tokens. A *long* wrong answer gets a smaller penalty per token than a short wrong one. So the model learns that if you're going to be wrong, be wrong at length. Part of the famous "response length keeps growing" might be this, not deeper thinking.
- **Difficulty bias.** Dividing by the std gives questions with low variance (almost always right or almost always wrong) bigger weights.
- **Fix:** drop both normalisations. The advantage becomes just $$r_i - \mathrm{mean}(r)$$, which is basically REINFORCE with a leave-one-out-style baseline.

**[DAPO](https://arxiv.org/abs/2503.14476)** (ByteDance, 2025) is a list of fixes from running GRPO at scale:

- **Clip-higher**: use a bigger upper clip (e.g. 0.28) than lower (0.2), so rare good tokens can be boosted more. This stops *entropy collapse*, where the model becomes too confident and stops exploring.
- **Dynamic sampling**: throw away groups where everyone got the same reward (zero advantage, see the table) and sample more prompts until the batch is full of useful ones.
- **Token-level loss**: average over all tokens in the batch, not per answer then per batch, so long answers aren't under-weighted.
- **Overlong reward shaping**: softly penalise answers that run past the length limit instead of silently cutting them.
- They also drop the KL term entirely: for reasoning, they *want* the model to move far from the start.

Takeaway: "GRPO" today means a family of recipes. When a paper says it used GRPO, check which normalisations and which KL it kept.

## What can go wrong (beyond the bugs)

- **Reward hacking still happens**, just differently: if the checker accepts `\boxed{}` anywhere, the model may print several answers. Verifiers need to be strict.
- **Sampling is the bottleneck.** $$G$$ answers per prompt, each maybe thousands of tokens long. Generation, not the gradient step, dominates the cost, so real systems split inference workers from training workers.
- **Only outcome rewards.** Every token in a correct answer gets the same credit, including the useless detours. Process reward models try to fix this; R1 tried and dropped them (see the [R1 page](/demos/deepseek-r1/)).

## In one sentence

GRPO is PPO where the critic is replaced by "how did this answer do compared to the other answers to the same question".

← back to [the map](/demos/post-training/)