---
title: "RLVR and DeepSeek-R1"
date: 2026-12-17
description: Reward = "is the answer right?". How R1-Zero learned to think with no SFT, why R1 still needed it, and what they tried that failed.
hidden: true
---

*Part of [LLM post-training, the map](/demos/post-training/). The algorithm is on the [GRPO page](/demos/grpo/).*

## RLVR: skip the reward model

**RL with verifiable rewards** (the name comes from [Tülu 3](https://arxiv.org/abs/2411.15124)): on tasks where a program can check the answer, the reward is that program.

- **Maths**: does the final answer (say, inside `\boxed{}`) match the reference?
- **Code**: do the unit tests pass?
- **Format**: did the model put its reasoning inside `<think>...</think>`?

No reward model means no RM blind spots to exploit, and no human labels per sample. The price: it only works where you can verify, and a 0/1 reward is very sparse.

## R1-Zero: RL straight on the base model

[DeepSeek-R1](https://arxiv.org/abs/2501.12948) (January 2025) started with an experiment that sounded a bit crazy: take the **base** model (DeepSeek-V3-Base, no SFT at all), and run [GRPO](/demos/grpo/) with only two rule-based rewards: **accuracy** and **format**. The prompt template just says: think first, then answer.

What happened:

- AIME 2024 pass@1 went from **15.6% to 71.0%** (86.7% with majority voting over 64 samples), roughly matching OpenAI's o1-0912 at the time.
- **Responses got longer on their own.** Nobody asked for long chains of thought; the model found that thinking longer gets more answers right.
- **Behaviours emerged**: re-checking, trying another approach, and the famous **"aha moment", where the model writes something like *"Wait, wait. Wait. That's an aha moment I can flag here"* and re-evaluates its own solution.

The big claim: **reasoning can be incentivised with RL alone**, without showing the model a single example of how to reason.

## But R1-Zero was messy

Its chains of thought were **hard to read** and **mixed languages** (Chinese and English in the same answer). Great at AIME, awkward as an assistant.

## R1: the four-stage recipe

The final R1 fixes this with a sandwich of SFT and RL:

1. **Cold start (SFT)**: fine-tune V3-Base on a few thousand long, readable chain-of-thought examples. RL then starts from "readable reasoner", not "raw autocomplete".
2. **Reasoning RL**: GRPO on maths, code, science and logic, with the rule-based rewards plus a **language-consistency reward** (fraction of the CoT in the target language). It slightly hurts benchmarks but makes outputs readable. A trade-off they chose on purpose.
3. **Rejection sampling + SFT**: use the RL checkpoint to generate lots of answers, keep the good ones (about 600k reasoning samples), add about 200k non-reasoning samples (writing, QA, ...), and SFT again **from V3-Base**, on all ~800k.
4. **RL for all scenarios**: a last RL stage with rule-based rewards for reasoning and reward models for helpfulness and harmlessness on everything else.

Notice it's [SFT](/demos/sft/) → RLVR → SFT → RLVR + [RLHF](/demos/rlhf/). The boxes on the map are a recipe, not a sequence.

## Distillation: the plot twist

They then took the 800k samples from stage 3 and did **plain SFT** on smaller open models (Qwen2.5 and Llama, 1.5B to 70B). No RL at all on the small models.

- The distilled models were very strong for their size (the 32B and 70B ones beat o1-mini on several reasoning benchmarks).
- They also ran large-scale RL directly on Qwen-32B-Base. It ended up roughly on par with QwQ-32B-Preview, and **clearly worse than just distilling R1** into the same model.

Their conclusion: distilling a strong reasoner into a small model beats RL on the small model, but pushing the frontier still needs a big base model and RL. (CME295 Lecture 4 covers *on-policy* distillation, a newer twist where the student generates and the teacher grades its tokens.)

## What they tried and dropped (read this section!)

The paper has an "Unsuccessful attempts" section, which is rare and gold for interviews:

- **Process reward models (PRMs)**: grading every reasoning step sounded better than grading only the final answer. In practice: hard to define a "step", hard to label steps correctly, and a model-based PRM invites reward hacking. Not worth it at scale.
- **Monte Carlo Tree Search** (AlphaGo-style): the search space of text is way bigger than Go, and training a good value model to guide the search was too hard.

Both are "more structure" ideas that lost to "simple outcome reward + lots of RL". A pattern worth remembering.

## Things to think about while reading

- **Is it "emergence", or was it already in the base model?** Later work (e.g. [Dr. GRPO](https://arxiv.org/abs/2503.20783)) found base models already show some self-reflection before RL. RL may amplify behaviours more than create them.
- **Is longer thinking always better?** Part of the length growth may be GRPO's length bias (see the [GRPO page](/demos/grpo/)). Later systems add explicit length control (Kimi 1.5's length penalty, Qwen 3's thinking budget).
- **Verifiers everywhere?** RLVR is great where answers are checkable. What's the verifier for "write a good email" or "manage my calendar"? This is where the agent research questions start.

## R1 in one picture (words version)

| Model | Recipe | Good at | Problem |
| --- | --- | --- | --- |
| R1-Zero | base → GRPO (rules only) | reasoning benchmarks | unreadable, mixed languages |
| R1 | cold-start SFT → RL → RS + SFT → RL | reasoning + general assistant | expensive multi-stage pipeline |
| R1-Distill | SFT on R1's 800k samples | strong reasoning for small sizes | ceiling = the teacher |

## In one sentence

DeepSeek-R1 showed that rewarding only correct final answers with GRPO is enough to make long reasoning emerge, and that a few rounds of SFT make it readable, and distillation makes it cheap.

← back to [the map](/demos/post-training/)