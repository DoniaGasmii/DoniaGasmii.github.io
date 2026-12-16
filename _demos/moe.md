---
title: Mixture of Experts
date: 2026-12-16
description: Router, experts, top-2, and why the experts aren't really experts.
---

Imagine having a model with, let's say, 671 billion parameters that, for every token it reads, only selects 37 billion. That's [DeepSeek-V3](https://arxiv.org/abs/2412.19437), which was built on an MoE architecture., which was built on an MoE architecture. An MoE selectively chooses which "expert" parameters to use for each token, which can cut the per-token cost while preserving or even improving performance.

By the end you'll know what a router is, why the "experts" aren't really experts, and you'll have built a tiny MoE yourself.

## TL;DR (for gen z)

- A normal transformer pushes every token through the same big feed-forward block (FFN). An MoE swaps that block for several smaller "experts" plus a router.
- For each token, the router picks the top 2 experts (out of 8 in Mixtral). The other 6 take a nap.
- You get the knowledge of a big model with the per-token compute of a small one. The catch: every expert still has to sit in memory.
- Plot twist: the experts don't specialise by topic. They specialise by things like syntax and token type.

![Dense model vs sparse MoE model](/assets/images/moe/moe-diagram.svg)

## The problem: big models are expensive to run

In the race to dominate AI, [bigger is usually better](https://www.ibm.com/think/insights/are-bigger-language-models-better) (better is relative to the use-case, here we mean companies developing LLMs, for which we've seen that scaling helped bring out reasoning capabilities that help solve complex tasks).

However, scaling a normal "dense" model, where every token works on every single parameter is problematic. Double the parameters and you roughly double the compute per token. Sadly, nature does not know infinity, so infinite compute is not a thing.

This is where MoE becomes a sophisticated piece of engineering by separating the two. You can grow the total parameter count, while keeping the cost per token fixed. In other words, you can increase the # of experts w/o affecting FLOPs.

**Fast forward to: does it actually work?** Yes. In [Switch Transformers](https://arxiv.org/abs/2101.03961) (Google, 2021), every model below costs the same compute per token; only the number of experts changes. Loss keeps dropping as experts are added, and the sparse models reach the dense model's quality up to 7× faster. Notice the diminishing returns, though: 1→16 experts helps a lot, 128→256 much less.

![Same compute per token, more experts, lower loss](/assets/images/moe/switch-scaling.png)
<p class="caption">Figure 1 (left) from Fedus, Zoph & Shazeer, <a href="https://jmlr.org/papers/v23/21-0998.html">Switch Transformers</a>, JMLR 2022, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</p>

![Same compute per token, MoE learns faster](/assets/images/moe/switch-speed.png)
<p class="caption">Figure 1 (right) from Fedus, Zoph & Shazeer, <a href="https://jmlr.org/papers/v23/21-0998.html">Switch Transformers</a>, JMLR 2022, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</p>

## The math (two equations, I promise)

First, the router decides who works:

$$G(x) = \mathrm{Softmax}\big(\mathrm{TopK}(x \cdot W_g)\big)$$

In plain words: score every expert with one matrix multiply, keep the 2 best scores, and turn them into weights that add up to 1. Every other expert gets a weight of exactly 0, so it never runs.

Then the output is a weighted mix of the chosen experts:

$$y = \sum_{i=1}^{8} G(x)_i \cdot \mathrm{Expert}_i(x)$$

That's it. That's the whole trick.

Small detail: TopK happens *before* the softmax. That's why the 2 surviving weights sum to 1 and the losers cost zero compute. And you lose nothing by switching order: a softmax over *all four* scores gives 0.52, 0.09, 0.35, 0.04, and rescaling the top two to sum to 1 gives 0.52 / 0.87 ≈ 0.60 and 0.35 / 0.87 ≈ 0.40. Same answer, TopK-first is just the cheaper way to get there.

<h3 class="pink">A tiny worked example</h3>
 
Say we have 4 experts, and for one token the router outputs these scores ($$x \cdot W_g$$):
 
| Expert | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Score | 2.1 | 0.3 | 1.7 | −0.5 |
 
**Step 1: TopK (k = 2).** Keep the two highest scores, experts 1 and 3. The others become $$-\infty$$:
 
$$[\,2.1,\; -\infty,\; 1.7,\; -\infty\,]$$
 
**Step 2: Softmax.** Since $$e^{-\infty} = 0$$, only the two survivors share the weight:
 
$$G_1 = \frac{e^{2.1}}{e^{2.1} + e^{1.7}} = \frac{8.17}{8.17 + 5.47} \approx 0.60 \qquad G_3 \approx 0.40$$
 
**Step 3: Mix.** Only experts 1 and 3 run on this token:
 
$$y = 0.60 \cdot \mathrm{Expert}_1(x) + 0.40 \cdot \mathrm{Expert}_3(x)$$
 
Experts 2 and 4 cost exactly nothing for this token. With 4 experts and k = 2, that's half the FFN compute; with Mixtral's 8 experts, a quarter.

## Build one yourself (about 30 lines)

Here's a full MoE layer in plain PyTorch.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
 
class Expert(nn.Module):
    """One expert = one SwiGLU feed-forward network."""
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
 
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
 
class MoE(nn.Module):
    def __init__(self, d=64, h=256, n_experts=8, k=2):
        super().__init__()
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(Expert(d, h) for _ in range(n_experts))
        self.k = k
 
    def forward(self, x):                        # x: (tokens, d)
        logits = self.router(x)                  # (tokens, n_experts)
        top_vals, top_idx = logits.topk(self.k, dim=-1)
        weights = F.softmax(top_vals, dim=-1)    # top-k first, then softmax
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (top_idx == e).nonzero(as_tuple=True)
            if tok.numel():                      # skip experts nobody picked
                out[tok] += weights[tok, slot, None] * expert(x[tok])
        return out
```

The loop over experts is slow but easy to follow. Real implementations batch all of this on the GPU.

## Plot twist: the experts aren't really experts

You'd expect one expert for maths, one for code, one for poetry. The Mixtral team checked, and nope:

- **No topic specialists.** Expert usage looks about the same on ArXiv papers, PubMed abstracts and philosophy texts.
- **Syntax specialists instead.** In Python code, `self` and indentation tokens tend to go to the same experts.
- **Neighbours stick together.** In deeper layers, consecutive tokens pick the same expert much more often than chance would predict.

So "expert 3 is the maths expert" is a lovely story. It's also mostly wrong.

*[TODO: if you reproduce this on the tiny model in your repo, put your own plot here.]*

## What can go wrong (spoiler: quite a bit)

- **Expert collapse.** The router falls in love with 1 or 2 experts early on. They get all the tokens, so they get better, so they get even more tokens. The rest never learn anything. The usual fix is an extra "load-balancing" loss that penalises uneven usage.
- **Traffic jams across GPUs.** Experts often live on different GPUs. If everyone wants the same expert, that GPU becomes the bottleneck.
- **Memory doesn't shrink.** MoE saves compute, not memory. All 47B parameters still have to fit somewhere.

## Where MoEs went next

Mixtral wasn't the first MoE, and it definitely wasn't the last. A few ideas worth knowing by name:

- **Top-1 routing** (Switch Transformer): one expert per token. Even cheaper, a bit riskier.
- **Capacity factor and token dropping**: each expert gets a fixed number of slots, and tokens that don't fit get skipped.
- **Fine-grained and shared experts** (DeepSeekMoE): many small experts, plus a few that every token always uses.

*[TODO: add the recent MoE models you want to mention, and check their current numbers.]*

## Cheat sheet (screenshot this before your exam or interview)

| Term | What it means |
| --- | --- |
| Expert | One feed-forward network. Mixtral has 8 per layer. |
| Router (gate) | A tiny linear layer that scores the experts for each token. |
| Top-k | How many experts each token uses (2 in Mixtral). |
| Sparse vs dense | Sparse: only some weights run per token. Dense: all of them do. |
| Total vs active parameters | Everything stored (about 47B) vs what one token actually uses (about 13B). |
| Load-balancing loss | An extra loss that stops the router from playing favourites. |
| Expert parallelism | Putting different experts on different GPUs. |
| Capacity factor | How many tokens one expert can take before the extras are dropped. |

## Where to go next

- [Stanford CS336, Lecture 4: Mixture of experts](https://www.youtube.com/watch?v=LPv1KfUXLCo) (Spring 2025). The best 80 minutes you'll spend on this topic.
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (Mistral AI, 2024). Short, readable, and the source of the plot twist above.
- [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538) (Shazeer et al., 2017). Where the modern MoE layer started.
- [Switch Transformers](https://arxiv.org/abs/2101.03961) (Fedus et al., 2021). Top-1 routing and the load-balancing loss.
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024). Fine-grained and shared experts.
- [MoE-from-scratch](https://github.com/DoniaGasmii/MoE-from-scratch): my repo with the code from this post.

## That's it hihi

If you only remember one sentence: an MoE is a router plus a bunch of feed-forward networks, and only a couple of them run for each token.

Everything else (load balancing, GPU juggling, fancy routing) is engineering to make that one idea work at scale.

Found a mistake or have a question? Leave a comment below or find me on [LinkedIn](https://www.linkedin.com/in/donia-epfl/) or [GitHub](https://github.com/DoniaGasmii).