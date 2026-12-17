---
title: "Supervised fine-tuning (SFT)"
date: 2026-12-17
description: Copy good answers, but only grade the answer part.
hidden: true
---

*Part of [LLM post-training, the map](/demos/post-training/).*

## The idea

Take a pretrained model. Show it pairs of (prompt, good answer). Train it with the *same* next-token loss as pretraining. That's it. The model learns to respond like an assistant instead of continuing the prompt like a web page.

## The one twist: only grade the answer

The prompt is given, not generated, so we don't want the model to be graded on predicting it. We mask the prompt tokens out of the loss:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t \,\in\, \text{answer}} \log \pi_\theta\big(y_t \mid x,\, y_{<t}\big)$$

In plain words: sum the usual cross-entropy, but only over the tokens of the answer $$y$$. The prompt $$x$$ is context, not homework.

```python
import torch.nn.functional as F

def sft_loss(logits, input_ids, prompt_len):
    # logits: (T, vocab) for one sequence = prompt + answer
    labels = input_ids.clone()
    labels[:prompt_len] = -100              # -100 = "ignore me" in PyTorch
    # predict token t+1 from position t
    return F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100)
```

In practice the "prompt" is a whole **chat template**: system message, user turn, special tokens like `<|user|>` and `<|assistant|>`. In a multi-turn chat you usually train on all assistant turns and mask everything else.

## Quality beats quantity (two famous results)

- **[LIMA](https://arxiv.org/abs/2305.11206)** (Meta, 2023): only 1,000 carefully picked examples gave a surprisingly good assistant. Their *superficial alignment hypothesis*: the knowledge comes from pretraining; SFT mostly teaches the style and format.
- **[Llama 2](https://arxiv.org/abs/2307.09288)**, Section 3.1, literally titled "Quality Is All You Need": they stopped at about 27k of their own high-quality annotations instead of using millions of third-party examples, and found that answers written by the SFT model were often competitive with human-written ones.

## Why SFT isn't enough

- **The model never sees its own mistakes.** It's trained on perfect prefixes written by someone else, then at test time it has to continue *its own* imperfect prefixes. (This mismatch is called *exposure bias*.)
- **The ceiling is the annotator.** Imitation can't beat the demonstrations. Comparing two answers is easier than writing a perfect one, which is the whole pitch for [RLHF](/demos/rlhf/).
- **It can teach the model to make things up.** If a demonstration states a fact the model doesn't actually know, you're rewarding confident guessing. One argument for why on-policy RL hallucinates less.

## SFT keeps coming back

SFT isn't just step 1. It shows up again and again in the pipeline:

- **Rejection sampling fine-tuning**: sample K answers from your current model, keep the best one by reward, SFT on it. Llama 2 did this before PPO; Llama 3 used it instead of PPO.
- **Cold start**: [DeepSeek-R1](/demos/deepseek-r1/) SFTs on a few thousand long chain-of-thought examples before RL, so the RL starts from readable reasoning.
- **Distillation**: SFT a small model on a big model's outputs. R1's small models are pure SFT, no RL.

## In one sentence

SFT is pretraining on a tiny, curated, masked dataset of good answers: it teaches the format, not the knowledge.

← back to [the map](/demos/post-training/)