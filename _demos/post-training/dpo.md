---
title: "DPO: RLHF without the RL"
date: 2026-12-17
description: Your language model is secretly a reward model. The derivation in five lines, a worked example, and the catch.
hidden: true
---

*Part of [LLM post-training, the map](/demos/post-training/). Read [RLHF](/demos/rlhf/) first.*

## The pitch

RLHF needs a reward model, sampling, a critic, PPO, and a lot of patience. [DPO](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023) gets the same objective with **one loss on a fixed dataset of preference pairs**. No reward model, no sampling during training. The paper's subtitle is the whole idea: *"Your language model is secretly a reward model."*

## The derivation (five lines, I promise)

**1.** Start from the KL-regularised RLHF objective (the one equation from [the map](/demos/post-training/)):

$$\max_{\pi} \; \mathbb{E}\big[r(x, y)\big] - \beta\, \mathrm{KL}\big(\pi \,\|\, \pi_{\text{ref}}\big)$$

**2.** This has a closed-form solution. The optimal policy is the reference policy, reweighted by the exponentiated reward:

$$\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\!\Big(\tfrac{1}{\beta} r(x, y)\Big)$$

($$Z(x)$$ is a normaliser that sums over all possible answers, so we could never compute it.)

**3.** Flip it around and write the reward in terms of the policy:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

**4.** Plug that into Bradley–Terry, which only cares about the *difference* of two rewards for the same prompt. The annoying $$\beta \log Z(x)$$ appears in both and **cancels**.

**5.** Replace $$\pi^*$$ with the model we're training, and we get the DPO loss:

$$\mathcal{L}_{\text{DPO}} = -\log \sigma\Big( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} \;-\; \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \Big)$$

In plain words: it's the reward model loss from the RLHF page, where the "reward" of an answer is **how much more likely the policy makes it compared to the reference model**. Raise the chosen answer, lower the rejected one, relative to where you started.

<h3 class="pink">A tiny worked example</h3>

$$\beta = 0.1$$. Write $$\Delta_w$$ for $$\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)$$, and the same for $$\Delta_l$$.

- **At the start**, $$\pi_\theta = \pi_{\text{ref}}$$, so $$\Delta_w = \Delta_l = 0$$. The loss is $$-\log \sigma(0) = \log 2 \approx 0.69$$. Every DPO run starts at 0.69, which is a good sanity check for your code.
- **After some training**, say $$\Delta_w = +2$$ and $$\Delta_l = -1$$. The margin is $$0.1 \times (2 - (-1)) = 0.3$$, $$\sigma(0.3) = 0.57$$, loss $$= 0.55$$.

The implicit rewards $$\beta \Delta_w$$ and $$\beta \Delta_l$$ are worth logging during training. If *both* go down (the model makes the chosen answer less likely too, just less so), the loss still improves. That happens a lot, and it's one of DPO's known quirks.

```python
import torch.nn.functional as F

def dpo_loss(pi_logp_w, pi_logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    # each: (batch,) = sum of token log-probs of the full answer
    chosen = beta * (pi_logp_w - ref_logp_w)      # implicit reward of y_w
    rejected = beta * (pi_logp_l - ref_logp_l)    # implicit reward of y_l
    return -F.logsigmoid(chosen - rejected).mean()
```

The reference log-probs never change, so you can compute them once before training and throw the reference model away. Two models become one.

## What $$\beta$$ does

Small $$\beta$$: a long leash, the policy can move far from the reference. Large $$\beta$$: stays close. Typical values are 0.01 to 0.5. Too small and you overfit the preference data fast.

## The catch (why online RL didn't die)

- **Offline.** DPO learns from pairs written by some *other* model (or an older version of yours). It never tries its own answers and gets feedback on them. Online or iterative DPO (re-generate pairs with the current model, relabel, repeat) closes a lot of this gap, and is basically what Llama 3 does.
- **Overfitting to the pairs.** With near-deterministic preferences, the loss can push the rejected probability towards zero forever. [IPO](https://arxiv.org/abs/2310.12036) adds a fix for this.
- **Chosen probabilities can go down**, as in the worked example above. The model "wins" by hating the rejected answers more, not by liking the chosen ones.
- **It needs pairs.** If you only have thumbs-up/thumbs-down, see [KTO](https://arxiv.org/abs/2402.01306).

## The family (one line each)

- **IPO** (2023): a squared loss instead of log-sigmoid, so it stops pushing once the margin is reached.
- **KTO** (2024): works with single good/bad labels, no pairs needed.
- **ORPO** (2024): merges SFT and preference tuning into one loss, no reference model.
- **SimPO** (2024): no reference model; uses the length-normalised log-prob as the reward, plus a margin.

## Where you've seen it

[Mixtral-Instruct](https://arxiv.org/abs/2401.04088) is SFT then DPO. [Llama 3](https://arxiv.org/abs/2407.21783) replaced PPO with DPO (plus rejection sampling). [Tülu 3](https://arxiv.org/abs/2411.15124) uses DPO before its RLVR stage. It's the default preference step for open models.

## In one sentence

DPO rewrites the RLHF objective so the policy *is* the reward model, turning RL into a logistic-regression loss on preference pairs.

← back to [the map](/demos/post-training/)