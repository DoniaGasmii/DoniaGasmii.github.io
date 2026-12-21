---
title: LLM post-training, the map
date: 2026-12-17
description: SFT, RLHF, PPO, DPO, GRPO, RLVR and R1 on one page, plus the order I'm studying them in.
---


My first time playing with a pretrained LLM was a Modern NLP class project at EPFL: turn a tiny Qwen (0.6B) into a STEM tutor. As you'll see while studying post-training, even the giant base models (100B+) don't act like assistants out of the box. Now imagine a 0.6B one. 🙃 The model was... frustrating, let's say. Ask it a question, it asks you one back. Ask again, you get nonsense. We ended up swapping tips with other teams, trauma bonding with classmates, and the day it finally *answered* a question (wrongly) felt like winning a medal.
 
That's how I found out that a base model is just a well-read autocomplete. It's seen so many Q&A sites that "how do I solve this equation?" looks like the start of a list of more questions, not something to answer. Turning that into an assistant is **post-training**, and it's not for the weak. People get frustrated with models that have been carefully post-trained and aligned to human preferences, so imagine the frustration with ours. 😅
 
<img src="/assets/images/memes/yelling-at-claude.png" alt="Claude Code adds to CLAUDE.md: user yells at 11pm, apologizes at 11:04pm, will do it again" class="meme" style="width: 400px;">
 
Anyway, here's everything I learned.
 
This page is the map. Each big idea gets its own deeper page, linked below.

## TL;DR (for gen z)

- **SFT**: fine-tune the weights on (prompt, good answer) pairs with the usual next-token loss. Teaches the *format* and the behaviour sticks after training.
- **RLHF**: humans compare two answers and pick the better one. A reward model learns to predict their choice, then RL (usually PPO) updates the LLM to get high scores from it, while staying close to the original model. Aligns the answers with human *preferences*.
- **DPO**: same preference data, same goal, but no reward model and no RL. It trains directly on (prompt, chosen, rejected) triples, making the chosen answer more likely and the rejected one less likely.
- **RLVR + GRPO**: for problems with a checkable answer (maths, code), the reward comes from a program instead of humans: 1 if the answer is right, 0 if not. GRPO samples several answers to the same question and pushes up those that beat the group's average. This is how [DeepSeek-R1](/demos/deepseek-r1/) learned to reason.
- **Distillation**: once a big model reasons well, let a small model copy its outputs. Cheap, effective and cool.

![The post-training pipeline](/assets/images/post-training/post-training/pipeline.svg)
<p class="caption">The modern recipe, roughly. Every lab shuffles the boxes around.</p>

## The one equation behind (almost) all of it

Almost every method on this page is a different way of solving the same problem:

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \big[ r(x, y) \big] \;-\; \beta \, \mathrm{KL}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)$$

In plain words: **write answers that get a high reward, but don't drift too far from the model you started with.**

- $$\pi_\theta$$ is the model we're training (the *policy*, in RL vocabulary).
- $$r(x, y)$$ is the reward: a learned reward model (RLHF), or a checker that says right/wrong (RLVR).
- $$\pi_{\text{ref}}$$ is a frozen copy of the starting model, usually the SFT model.
- The KL term keeps the model close to where it started, like a dog on a leash: it can move, but not too far. Without it, the model drifts towards weird answers that trick the reward into high scores but that humans wouldn't like (*reward hacking*). $$\beta$$ sets how strict this is: bigger $$\beta$$, shorter leash.

Then each method is a different answer to *"how do we actually optimise this?"*:

| Method | Where the reward comes from | How it optimises | Deep dive |
| --- | --- | --- | --- |
| SFT | no reward, just copy demonstrations | cross-entropy | [SFT](/demos/sft/) |
| RLHF | reward model trained on human A-vs-B choices | PPO | [RLHF](/demos/rlhf/), [PPO](/demos/ppo/) |
| DPO | implicit, hidden in the policy itself | one classification-style loss | [DPO](/demos/dpo/) |
| RLVR | a program: unit tests, answer matching | GRPO (or PPO) | [GRPO](/demos/grpo/) |
| Reasoning models | RLVR + a bit of everything else | multi-stage | [DeepSeek-R1](/demos/deepseek-r1/) |
| A full industrial recipe | 2 reward models, 5 rounds | rejection sampling + PPO | [Llama 2](/demos/llama-2/) |

## How many models do you need in memory?

This sounds like an engineering detail. It's actually why the field moved from PPO to DPO and GRPO.

![PPO needs 4 networks, GRPO 2 plus a checker, DPO 2](/assets/images/post-training/post-training/models-in-memory.svg)

PPO needs four LLM-sized networks at once, and two of them are being trained. If your policy is 70B, that's a lot of GPUs, and a lot of hyperparameters that can go wrong. DPO and GRPO each delete a network (or two), which is most of their appeal.

## The study map (the order I'm going in)

I swap ☐ for ✅ as I finish things, so this page doubles as my progress bar. The ★ ones are the ones I'd keep if I only had a weekend.

### Phase 0: the big picture (one evening)

- ☐ ★ **"Give Me 42 Minutes, I'll Make LLM Post-Training Click Forever"** (Zachary Huang, YouTube). Ten methods in 42 minutes, great first pass.
- ☐ [Stanford CS224N, Lecture 10: Post-training](https://www.youtube.com/watch?v=35X6zlhoCy4) (Archit Sharma, 2024). Instruction tuning → RLHF → DPO, explained by one of the DPO authors.
- ☐ Read the TL;DR above again. It should feel obvious now.

### Phase 1: SFT, RLHF and DPO (the "make it an assistant" part)

- ☐ ★ [CS336, Lecture 15: Mid/Post-training](https://www.youtube.com/watch?v=2oH6PWPrYFo) (Spring 2026), or the [2025 version, Alignment: SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w). Watch one, skim the other.
- ☐ [InstructGPT](https://arxiv.org/abs/2203.02155) (Ouyang et al., 2022). Skim: Figure 2 is the whole RLHF recipe in one picture.
- ☐ ★ [Llama 2](https://arxiv.org/abs/2307.09288) (Touvron et al., 2023), **Section 3 only** (fine-tuning). Two reward models, rejection sampling, Ghost Attention. My notes: [Llama 2, read like a recipe](/demos/llama-2/).
- ☐ ★ [DPO](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023). Sections 4–5. The derivation is short and very satisfying.
- ☐ [Mixtral](https://arxiv.org/abs/2401.04088), Section 4 ("Instruction fine-tuning"). Two sentences: SFT then DPO. A nice example of DPO in a real release (and you already know the [MoE part](/demos/moe/)).

### Phase 2: RL for reasoning (the "make it think" part)

- ☐ ★ [CS336, Lecture 16: Alignment, RL](https://www.youtube.com/watch?v=46f2QTDB08Q) (Spring 2025). PPO → GRPO, then case studies: DeepSeek-R1, Kimi 1.5, Qwen 3.
- ☐ ★ [CME295, Lecture 4: RL with LLMs](https://www.youtube.com/watch?v=3Vaj0Oka_t4) (Autumn 2026). REINFORCE → PPO → GRPO → DAPO / Dr. GRPO → on-policy distillation. The most up to date of the lot.
- ☐ [DeepSeekMath](https://arxiv.org/abs/2402.03300) (Shao et al., 2024), Section 4. Where GRPO was born. Notes on the [GRPO page](/demos/grpo/).
- ☐ ★ [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (DeepSeek-AI, 2025). Read the whole thing, including "Unsuccessful attempts". Notes on the [R1 page](/demos/deepseek-r1/).

### Phase 3: reflect (and connect to agents)

- ☐ [Llama 3](https://arxiv.org/abs/2407.21783), Section 4 (post-training). Plot twist: Meta dropped PPO for rejection sampling + DPO. Why?
- ☐ [Tülu 3](https://arxiv.org/abs/2411.15124) (AI2, 2024). Fully open recipe: SFT → DPO → RLVR. The paper that named RLVR.
- ☐ [DAPO](https://arxiv.org/abs/2503.14476) and [Dr. GRPO](https://arxiv.org/abs/2503.20783) (2025). Two short papers on what's broken in GRPO.
- ☐ Answer the questions at the bottom of this page out loud. If I can't, back to the deep dives.

**The reference book for all of it:** Nathan Lambert's free [RLHF book](https://rlhfbook.com). When a lecture goes too fast, the chapter on that topic usually fixes it.

## The methods in one paragraph each

**[SFT](/demos/sft/)** is plain next-token prediction on (prompt, good answer) pairs, but the loss only counts the answer tokens. It's cheap, stable, and teaches the model *how* to respond. Its limit: the model can only be as good as the demonstrations, and it never sees its own mistakes.

**[RLHF](/demos/rlhf/)** fixes that by letting the model generate, then grading it. Humans compare two answers, a reward model learns to predict which one they'd pick (the Bradley–Terry model), and RL maximises that predicted reward with the KL leash. Comparing is much easier for humans than writing a perfect answer, which is why it scales.

**[PPO](/demos/ppo/)** is the RL algorithm classic RLHF uses. It's a policy gradient method with one big safety feature: it clips each update so the new policy can't move too far from the old one in one step. Stable, but heavy: a critic network, lots of knobs.

**[DPO](/demos/dpo/)** notices that the KL-regularised objective has a closed-form optimal policy, and uses it to rewrite the reward in terms of the policy itself. The reward model disappears, and RLHF becomes a single supervised loss on preference pairs. Simple and cheap, but it learns from a fixed dataset (offline), so it never explores.

**[GRPO](/demos/grpo/)** keeps PPO's clipping but throws away the critic. For each question, sample a *group* of answers, and score each answer relative to the group's average. Above average → push up, below → push down. Perfect for verifiable rewards, where a critic is hard to learn anyway.

**[RLVR and DeepSeek-R1](/demos/deepseek-r1/)**: if the reward is just "is the final answer correct?", there's nothing to hack (well, less). DeepSeek ran GRPO directly on a base model with only a correctness reward and a format reward, and long chain-of-thought, self-checking and "wait, let me re-check" *emerged* on their own.

## Where this is going (tool use and agents)

The jump from reasoning to agents is smaller than it looks. An agent episode is just a long answer where some of the "tokens" are tool calls, and the environment writes some of the text back (search results, test outputs, a calendar). Same objective, same GRPO-style algorithms; what changes is the environment and the reward: did the code pass the tests, did the calendar event get created, did the task finish? The hard parts move to building environments, writing verifiers that can't be gamed, and assigning credit over very long episodes. I'll write a separate page on agentic RL once I've studied it properly.

## Cheat sheet

| Term | What it means |
| --- | --- |
| Policy $$\pi_\theta$$ | The LLM we're training. An "action" is a token, an "episode" is one full answer. |
| Reference model $$\pi_{\text{ref}}$$ | Frozen copy of the starting (usually SFT) model, for the KL leash. |
| Reward model (RM) | An LLM with a scalar head, trained on A-vs-B human choices. |
| Bradley–Terry | $$P(A \succ B) = \sigma(r_A - r_B)$$. The model behind every preference loss here. |
| Advantage | How much better an answer (or token) did than expected. The thing policy gradients multiply by. |
| Critic / value model | Network that predicts expected reward, used as the "expected" in the advantage. PPO has one, GRPO doesn't. |
| On-policy vs offline | Learning from the model's own fresh samples (PPO, GRPO) vs from a fixed dataset (SFT, DPO). |
| Rejection sampling FT | Sample K answers, keep the best by reward, SFT on those. Boring, strong, used by Llama 2, Llama 3 and R1. |
| Reward hacking | The policy finds answers the reward loves for the wrong reasons (too long, sycophantic, gaming the test). |
| RLVR | RL with verifiable rewards: correctness checked by a program, not a model. |
| Distillation | Train a small model with SFT on a big model's outputs (here, its reasoning traces). |

## Questions I'm still chewing on

I'll answer these in the deep dives as I go. If you've got good answers, the comments are open.

1. If DPO is mathematically equivalent to RLHF, why do frontier labs still run online RL?
2. Why did R1-Zero need *no* SFT to start reasoning, but the final R1 still uses SFT twice?
3. GRPO divides by the group's standard deviation. Dr. GRPO says that's a bug. Who's right, and when does it matter?
4. Distilling R1 into a small model beat running RL on that small model directly. What does that say about where reasoning "comes from"?
5. What does a verifiable reward look like for an agent managing my calendar, and how would the agent hack it?

## That's it (for now) hihi

If you remember one sentence: **post-training is "get high reward without wandering too far from where you started", and every method is a different trade-off between how good the reward signal is and how expensive it is to optimise.**