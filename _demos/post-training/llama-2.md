---
title: "Llama 2, read like a recipe"
date: 2026-12-17
description: "The most detailed public RLHF recipe from a big lab: two reward models, five rounds, Ghost Attention, and what they'd rather you didn't ask."
hidden: true
---

*Part of [LLM post-training, the map](/demos/post-training/). Read [RLHF](/demos/rlhf/) first if "reward model" is a new word.*

In July 2023, open chat models were... fine. The base models were good, but the closed assistants had a secret sauce called RLHF that nobody had published properly. [Llama 2](https://arxiv.org/abs/2307.09288) (Touvron et al., 2023) published the sauce: 77 pages, and about half of them are about post-training. This page is my reading of **Section 3 (fine-tuning)** and **Section 4 (safety)**. Section 2 (pretraining) is the warm-up act.

## TL;DR (for gen z)

- **Base model**: 7B, 13B, 70B, trained on 2T tokens with a 4k context. (A 34B was trained too, but not released.)
- **SFT**: about 27k *very good* examples beat millions of okay ones.
- **Two reward models**: one for helpfulness, one for safety, because one model trying to do both does both badly.
- **Five rounds of RLHF**: collect preferences on the current model, retrain the reward models, improve the model, repeat.
- **Mostly rejection sampling, PPO at the end**: sample many answers, keep the best, fine-tune on it. Boring, strong.
- **Ghost Attention**: a data trick so the model remembers "talk like a pirate" for more than two turns.

## The recipe, step by step

### 1. SFT: "Quality Is All You Need"

They started from public instruction datasets, then noticed the data was too uneven. So they collected their own: they stopped at **27,540** carefully written annotations, and found that answers sampled from the resulting model were often as good as the human-written ones. Same lesson as [LIMA](https://arxiv.org/abs/2305.11206): SFT teaches format, and a small clean set does that best. Details on the [SFT page](/demos/sft/) (loss only on answer tokens, prompts and answers joined with a special token).

### 2. Preference data: binary, with a strength label

Annotators write a prompt, see two answers (from different model variants and temperatures, so they're actually different), pick one, and say **how much** better it is: *significantly better, better, slightly better,* or *negligibly better / unsure*. Each comparison is also tagged as being about **helpfulness** or **safety**.

Meta collected over **1.4 million** of these, in weekly batches, and mixed in open preference datasets (from Anthropic, OpenAI and others).

### 3. Two reward models, with a margin

Both reward models start from the chat model's own checkpoints, so they "know" what the policy knows. The loss is the usual Bradley–Terry one, plus a **margin** $$m(r)$$ that depends on how confident the annotator was:

$$\mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\theta(x, y_c) - r_\theta(x, y_r) - m(r)\big)$$

In plain words: for "significantly better" pairs, the reward gap has to be big before the loss is happy. For "negligibly better" pairs, a tiny gap is enough. They found this helps most on the clear-cut pairs, which is where you'd want it.

Two things they report that are worth remembering:

- **Reward model accuracy is close to a coin flip on the "negligibly better" pairs.** No surprise: humans barely agree on those either.
- **Accuracy was still going up** with more data and bigger reward models. The reward model was a bottleneck, not a solved part.

### 4. Iterative RLHF: V1 to V5

The policy changes every round, so the reward model has to keep seeing *its* outputs. Each round: sample from the current model, get new human preferences, retrain the reward models, fine-tune.

Two ways to use the reward model:

- **Rejection sampling fine-tuning**: for each prompt, sample $$K$$ answers, score them, keep the best one, and do SFT on it. They call this *breadth*: many samples per prompt, one update.
- **PPO**: the RL way, one sample at a time, many small updates. They call this *depth*. (See the [PPO page](/demos/ppo/).)

Up to V4 they used **only rejection sampling**. From then on: rejection sampling first, then PPO on top. And they only did rejection sampling with the **70B** model; the smaller models were fine-tuned on its best samples. (That's distillation, before it was cool. Well, before it was cool *again*.)

### 5. The PPO reward: a gate between two models

During PPO, the reward comes from one of the two reward models, picked by a simple rule:

$$R_c(x, y) = \begin{cases} R_s(x, y) & \text{if the prompt is tagged as risky, or } R_s(x, y) < 0.15 \\ R_h(x, y) & \text{otherwise} \end{cases}$$

then the usual KL leash to the reference model is added. In plain words: if safety might be an issue, the safety model decides; otherwise, the helpfulness model does. Simple, and very hand-tuned (hold that thought).

### 6. Ghost Attention (GAtt)

Problem: tell the chat model "always answer in haiku" in the first turn, and by turn three it has forgotten. The fix is a data trick, not an architecture change:

1. Take a multi-turn conversation and **add the instruction to every user message**.
2. Sample answers from the model with that help, so every answer follows the instruction.
3. For training, **remove the instruction from all turns except the first**, and don't train on the earlier turns.

Now the training data shows the model following an instruction it only saw once, many turns ago. The name comes from the attention maps: the model keeps "looking at" the system message throughout the conversation, like a ghost.

### 7. Safety: three tools

- **Safety SFT** on adversarial prompts with safe answers written by annotators.
- **Safety RLHF** with the safety reward model.
- **Context distillation**: generate answers with a preprompt like *"You are a safe and responsible assistant"*, then train on those answers *without* the preprompt, so the behaviour is baked in. They only kept a distilled answer if the safety reward model scored it better than the original, because the preprompt sometimes made helpful answers worse.

Plus red-teaming with more than 350 people.

## What went wrong (my favourite part)

- **The model forgot things between rounds.** When each round trained only on samples from the previous round, some abilities regressed (they mention rhyming poems getting worse). The fix: keep the **best samples from all previous rounds**. If you've studied continual learning, that's replay, and it's nice to see it show up in a production pipeline.
- **More safety data meant more false refusals.** The model started refusing harmless prompts that *sound* dangerous ("how do I kill a process?"). Helpfulness on normal prompts stayed roughly the same, but the borderline cases got worse.
- **The preprompt sometimes hurt.** Context distillation on prompts that weren't actually risky made answers vaguer, hence the "only keep it if the safety RM says it's better" rule.

## Surprises they report

- **RLHF beat the annotators.** On some prompts the model's writing ended up better than what annotators wrote themselves. Humans are better judges than writers, so preferences can push past the demonstrations.
- **RLHF adapts the temperature.** After RLHF, answers to factual prompts became much less diverse (good, there's one right answer), while creative prompts kept their variety.
- **Some zero-shot tool use** appeared, without tool training.

## How they evaluated

- **Reward models** as a cheap, quick metric during development.
- **Human evaluation** on about 4,000 prompts against ChatGPT, PaLM, Falcon, MPT and Vicuna. The 70B chat model won about 36% of comparisons against ChatGPT and tied 31.5%.
- **GPT-4 as a judge**, as a sanity check.
- **Safety benchmarks** (TruthfulQA, ToxiGen, BOLD) and red-teaming.

## Things a reviewer would ask

1. **How much did PPO actually add?** There's no clean ablation of rejection sampling alone vs rejection sampling + PPO. Llama 3 then dropped PPO for DPO, which suggests "not enough to be worth the pain".
2. **The evaluation is partly circular.** Reward models guide training *and* serve as metrics. The human evaluation is in-house, small, mostly single-turn, and has no coding or reasoning prompts.
3. **The safety gate is hand-tuned.** A threshold of 0.15 plus a prompt tag. Where's the curve that shows the helpfulness–safety trade-off as you move it?
4. **Little analysis of reward hacking.** We get reward-model accuracy, not a study of *where* it's wrong or how the policy exploits it.
5. **It's expensive.** Over a million human comparisons is something only a few labs can do, and part of why DPO and AI feedback took over.

## Ideas to steal (for your own designs)

- **One reward per objective, plus a rule to combine them**, whenever goals conflict: helpful vs safe, helpful vs private, fast vs correct.
- **Use the annotator's confidence** (the margin) instead of throwing it away.
- **Collect data on-policy, round by round**, so the reward model keeps up with the model.
- **Rejection sampling before RL**: cheap, stable, most of the gain.
- **Replay the best past samples** to avoid forgetting.
- **Train the big model, distil to the small ones.**
- **Context distillation**: turn a prompt into a trained-in behaviour.
- **Always track false refusals** next to safety metrics.

## Llama 2 vs the rest of the family

| | Llama 2 (2023) | Llama 3 (2024) | DeepSeek-R1 (2025) |
| --- | --- | --- | --- |
| Preference step | rejection sampling, then PPO | rejection sampling, then DPO | GRPO |
| Reward | 2 reward models (helpful, safe) | reward model | rules for reasoning, reward models for the rest |
| Rounds | 5 | 6 | 4 stages |
| Small models | trained on 70B's best samples | helped by 405B's outputs | distilled from R1 |

Same skeleton every time: SFT, sample, score, keep the best, repeat. What changes is where the score comes from. Notes on the others: [DPO](/demos/dpo/), [DeepSeek-R1](/demos/deepseek-r1/).

## Questions I'm still chewing on

1. Why two reward models and not one model with two heads, or one reward model with a safety-aware prompt?
2. If rejection sampling did most of the work, what exactly is PPO good at that best-of-$$K$$ isn't?
3. Could the reward model's *uncertainty* replace the hand-tuned 0.15 threshold?
4. What would a "third reward model" look like for an agent: one that protects people who aren't in the conversation at all?

## In one sentence

Llama 2 is InstructGPT's recipe made industrial: better SFT data, two reward models, five rounds of fresh preferences, and mostly rejection sampling, with PPO as the final polish.

← back to [RLHF](/demos/rlhf/) · [the map](/demos/post-training/)