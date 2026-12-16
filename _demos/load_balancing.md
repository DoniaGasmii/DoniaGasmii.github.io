---
title: "Load balancing in MoEs"
date: 2026-12-16
description: Why routers play favourites, and the small extra loss that stops them.
hidden: true   # only reachable from the MoE post, not listed on /demos/
---

*Part of [Mixture of Experts](/demos/moe/). Read that first if "router" and "expert" are new words.*

## The problem: expert collapse

At the start of training, the router is random. By luck, one expert gets slightly more tokens. It trains more, gets slightly better, so the router sends it even more tokens. Rich get richer.

After a while, 1 or 2 experts do all the work and the others never learn anything. You're paying memory for 8 experts and getting the brain of 2.

## The fix: punish uneven usage

The [Switch Transformer](https://arxiv.org/abs/2101.03961) adds a small extra term to the training loss. For a batch of tokens and $$N$$ experts, measure two things per expert $$i$$:

- $$f_i$$: the **fraction of tokens actually sent** to expert $$i$$.
- $$P_i$$: the **average probability** the router gave expert $$i$$, over all tokens.

Then:

$$\mathcal{L}_{\text{balance}} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i$$

It's added to the normal language-modelling loss, with a small weight ($$\alpha = 0.01$$ in Switch), so it nudges the router without taking over.

**Why it works:** the sum is smallest when tokens are spread evenly. If one expert hogs the tokens (big $$f_i$$) *and* the router keeps favouring it (big $$P_i$$), their product blows up.

**Why two terms and not one?** $$f_i$$ comes from a hard choice (which expert won), so you can't backpropagate through it. $$P_i$$ comes straight from the softmax, so it *is* differentiable. The gradient flows through $$P_i$$, and $$f_i$$ tells it where to push hardest: lower the probabilities of the overloaded experts.

<h3 class="pink">A tiny worked example</h3>

4 experts, $$N = 4$$:

| | Expert 1 | Expert 2 | Expert 3 | Expert 4 | $$N \sum f_i P_i$$ |
| --- | --- | --- | --- | --- | --- |
| **Balanced** | $$f$$ = 0.25, $$P$$ = 0.25 | 0.25, 0.25 | 0.25, 0.25 | 0.25, 0.25 | **1.0** (the minimum) |
| **Collapsing** | $$f$$ = 0.75, $$P$$ = 0.60 | 0.25, 0.30 | 0, 0.05 | 0, 0.05 | **2.1** |

The collapsing router pays twice the penalty, so training pushes it back towards sharing.

## Two other tricks you'll see

- **Capacity factor.** Each expert gets a fixed number of slots per batch. If too many tokens pick it, the extras are dropped and skip the layer (the residual connection carries them through). Crude, but it protects GPUs from traffic jams.
- **No extra loss at all.** [DeepSeek-V3](https://arxiv.org/abs/2412.19437) uses an auxiliary-loss-free approach: each expert gets a small bias added to its score, used only to *pick* experts. Overloaded experts get their bias lowered, idle ones get it raised. The balancing happens without adding a competing term to the loss.

## In one sentence

Load balancing is a small penalty that makes the router share tokens fairly, so every expert actually gets trained.

← back to [Mixture of Experts](/demos/moe/)