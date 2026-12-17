---
title: "RLHF and reward models"
date: 2026-12-17
description: Humans pick A or B, a reward model learns their taste, RL chases it. Plus Llama 2's version.
hidden: true
---

*Part of [LLM post-training, the map](/demos/post-training/). The RL algorithm itself is on the [PPO page](/demos/ppo/).*

## The recipe (InstructGPT, 2022)

[InstructGPT](https://arxiv.org/abs/2203.02155) made RLHF the standard in three steps:

1. **SFT** on human-written demonstrations ([SFT page](/demos/sft/)).
2. **Reward model**: sample several answers per prompt, humans rank them, train a model to predict the ranking.
3. **RL**: optimise the SFT model with PPO against the reward model, with a KL penalty to the SFT model.

The headline result: humans preferred the outputs of the **1.3B** InstructGPT over the **175B** GPT-3. Taste beat size by 100×.

## Step 2 in detail: the reward model

A reward model is an LLM (usually initialised from the SFT model) whose final layer outputs one number instead of next-token probabilities. Humans don't give it scores, though. They give it *comparisons*: "for prompt $$x$$, answer $$y_w$$ (winner) is better than $$y_l$$ (loser)".

We link scores to comparisons with the **Bradley–Terry model** (yes, the one from ranking chess players):

$$P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)$$

and train with plain logistic regression on the difference:

$$\mathcal{L}_{\text{RM}}(\phi) = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)$$

In plain words: push the winner's score up and the loser's score down until the gap is big. Only the *difference* matters, so the scale of rewards is arbitrary (people often normalise them).

```python
import torch.nn.functional as F

def reward_model_loss(r_chosen, r_rejected):
    # r_*: (batch,) scalar scores from the reward model
    return -F.logsigmoid(r_chosen - r_rejected).mean()
```

<h3 class="pink">A tiny worked example</h3>

The RM scores the chosen answer 1.0 and the rejected one 0.5. Then $$\sigma(0.5) = 0.62$$, so the RM is only 62% sure, and the loss is $$-\log 0.62 = 0.47$$. If the gap grows to 3, $$\sigma(3) = 0.95$$ and the loss drops to 0.05. Training stops caring once the RM is confident.

## Step 3: RL with a leash

Now we generate answers and score them:

$$R(x, y) = r_\phi(x, y) \;-\; \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

The second term is the per-sample KL penalty: if the policy makes an answer much more likely than the reference model would, it pays for it. In PPO-style implementations this penalty is usually spread over every token, and the RM score is added at the last token. Then [PPO](/demos/ppo/) maximises $$R$$.

## Llama 2's version (read Section 3)

*The long version, with everything that went wrong, is on its own page: [Llama 2, read like a recipe](/demos/llama-2/).*

[Llama 2](https://arxiv.org/abs/2307.09288) is the most detailed public RLHF recipe from a big lab. The design decisions worth remembering:

- **Two reward models: helpfulness and safety.** One model trying to reward both tends to compromise. At RL time they use the safety score on prompts that look risky (or when the safety score is low) and the helpfulness score otherwise.
- **A margin in the loss.** Annotators also said *how much* better ("significantly better" vs "negligibly better"). The RM loss gets a margin $$m$$ that's bigger for clear-cut pairs: $$-\log \sigma(r_w - r_l - m)$$.
- **Lots of their own data.** Over a million binary comparisons collected by Meta, in weekly batches.
- **Iterative RLHF, five rounds.** Collect preferences on the *current* model, retrain the RM, improve the model, repeat (V1 to V5). The RM has to keep up with a policy that keeps changing.
- **Rejection sampling, then PPO.** Early rounds used only rejection sampling fine-tuning (sample K answers, keep the best by RM, SFT on it). Later rounds did rejection sampling first, then PPO on top.
- **Ghost Attention (GAtt).** A data trick so the model remembers a system instruction ("always answer in emojis") over many turns: they add the instruction to every user turn when generating the training data, then remove it from all but the first turn and don't train on those earlier turns.

Bonus plot twist: in [Llama 3](https://arxiv.org/abs/2407.21783), Meta kept the reward model and rejection sampling, but replaced PPO with [DPO](/demos/dpo/), mostly for stability and compute.

## What can go wrong

- **Reward hacking / overoptimisation.** The RM is a model with blind spots. Push hard enough and the policy finds them: longer answers, more confident tone, flattering the user. [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) showed the "true" quality goes up then *down* as you optimise against a fixed RM. The KL leash slows this down; it doesn't fix it.
- **Annotators disagree** (and get tired). Llama 2 reports reward models agree with held-out human labels well on clear pairs and close to chance on "negligibly better" pairs.
- **Length bias.** Humans (and RMs trained on them) like longer answers. Many "improvements" in RLHF papers are partly just length.
- **Sycophancy.** If people prefer being agreed with, the RM learns that, and so does the policy.

## RLAIF (when the humans are also models)

[Constitutional AI](https://arxiv.org/abs/2212.08073) (Anthropic, 2022) replaced most human harmlessness labels with AI feedback guided by a written list of principles. Same pipeline, much cheaper labels. Today most preference data is at least partly AI-generated.

## In one sentence

RLHF turns "humans prefer A to B" into a number with a reward model, then uses RL to chase that number without wandering too far from the SFT model.

← back to [the map](/demos/post-training/)