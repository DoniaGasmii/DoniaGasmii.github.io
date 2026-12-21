---
title: Attention Layers
date: 2026-12-17
description: Scaled dot-product attention, the causal mask, multi-head attention and the KV cache, plus where to practise coding them for interviews.
---

*Part of [How LLMs work](/demos/how-llms-work/). This one shows up in ML coding interviews constantly, so at the end I point you to a good place to practise the code.*

## The idea in a couple sentences

Each token asks a question (**query**), advertises what it contains (**key**), and carries some content (**value**). A token's new representation is an average of everyone's values, weighted by how well its query matches their keys. That's it. A soft, learned lookup table.

## The formula, very simple

![Queries, keys and values for one token](/assets/images/llm-basics/attention/qkv.png)
<p class="caption">The whole thing for one token (token 2): its query is compared with every key, the scores go through a softmax, and the weights average the values. This picture skips the causal mask; with it, token 2 would only see tokens 1 and 2 (also there's a typo: it's a weighted average of the values*, not of the keys, that gives the output embedding of token 2).</p>

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)\,V$$

- $$Q, K, V$$ have shape (L, $$d_k$$): one row per token. They come from the same input $$X$$ through three learned matrices: $$Q = XW_Q$$, $$K = XW_K$$, $$V = XW_V$$.
- $$QK^\top$$ is (L, L): entry $$(i, j)$$ = how much token $$i$$ wants to look at token $$j$$.
- **Why divide by $$\sqrt{d_k}$$?** If the entries of $$q$$ and $$k$$ have variance 1, their dot product has variance $$d_k$$. Big scores make the softmax nearly one-hot, and then gradients almost vanish. Dividing by $$\sqrt{d_k}$$ brings the variance back to 1.
- $$M$$ is the **causal mask**: 0 where $$j \le i$$, $$-\infty$$ where $$j > i$$. After softmax, $$e^{-\infty} = 0$$, so future tokens get exactly zero weight.
- Softmax is taken **over each row** (over keys), so each token's weights sum to 1.
- Multiply by $$V$$: each output row is a weighted average of value rows.

![The causal mask on a 6-token sentence](/assets/images/llm-basics/attention/causal-mask.svg)
<p class="caption">The attention matrix after the causal mask and softmax. Row = the token doing the looking, column = the token being looked at. Everything above the diagonal is the future: its score is set to −∞, so its weight is 0.</p>

<h3 class="pink">A tiny worked example</h3>

One query, three keys, $$d_k = 4$$ (so $$\sqrt{d_k} = 2$$). Say the dot products $$q \cdot k_j$$ are $$[4, 2, 0]$$.

- Scale: $$[2, 1, 0]$$.
- Softmax: $$e^2, e^1, e^0 = 7.39, 2.72, 1$$, sum 11.1, so weights $$\approx [0.67, 0.24, 0.09]$$.
- Output: $$0.67\,v_1 + 0.24\,v_2 + 0.09\,v_3$$.

Without the scaling, the softmax of $$[4, 2, 0]$$ would be $$[0.87, 0.12, 0.02]$$: already much spikier, and it gets worse as $$d_k$$ grows.

## Multi-head attention
 
**Why one head isn't enough.** With one head, each token gets *one* set of attention weights: one row of the matrix above, one way of looking at the sentence. But a token often needs several things at once. In "the cat sat on the mat because *it* was tired", the word *it* needs to find the noun it refers to (*cat*) and also the verb next to it (*was*). A single softmax has to squeeze both into one blend of weights.
 
**The fix: several smaller attentions in parallel.** Instead of one attention with $$d_k = D$$, we run $$h$$ attentions (**heads**), each with $$d_k = D/h$$. We write this per-head size $$d_\text{head} = D/h$$.
 
![Multi-head attention: split, attend, concatenate, project](/assets/images/llm-basics/attention/multi-head.svg)
 
Step by step, for an input $$X$$ of shape (L, D):
 
1. **Project, per head.** Head $$i$$ has its own matrices $$W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$$ of shape ($$D$$, $$d_\text{head}$$). So it gets its own $$Q, K, V$$, each (L, $$d_\text{head}$$), and learns its own idea of "relevant".
2. **Attend, per head.** Each head runs the exact formula above on its own: its own (L, L) attention weights, its own output of shape (L, $$d_\text{head}$$).
3. **Concatenate.** Put the $$h$$ outputs side by side: $$h \times d_\text{head} = D$$ columns, so we're back to (L, D).
4. **Mix with $$W_O$$.** After concatenation, each block of columns only contains information from one head. A final learned matrix $$W_O$$ of shape (D, D) mixes them together.
 
$$\mathrm{MultiHead}(X) = \mathrm{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O, \qquad \text{head}_i = \mathrm{Attention}(XW_Q^{(i)}, XW_K^{(i)}, XW_V^{(i)})$$
 
**It costs the same as one head.** $$h$$ heads of width $$D/h$$ use the same number of parameters and multiplications for the projections as one head of width $$D$$: we don't add width, we split it. GPT-2 small: $$D = 768$$, $$h = 12$$, so $$d_\text{head} = 64$$. (The one extra cost: each head has its own (L, L) score matrix.)
 
**In code, no loop over heads.** All heads are computed at once. One big $$W_Q$$ of shape (D, D) is just the $$h$$ per-head matrices placed side by side, so $$XW_Q$$ gives all heads' queries in one multiplication. Then a reshape separates them, with $$B$$ the batch size:
 
(B, L, D) → (B, L, h, $$d_\text{head}$$) → transpose → (B, h, L, $$d_\text{head}$$)
 
Attention then runs on every head in parallel (the head dimension acts like a second batch dimension), and the reverse transpose + reshape gives (B, L, D) back before $$W_O$$.
 
## The KV cache
 
An LLM generates text one token at a time. As before, $$L$$ is the number of tokens in the sequence: here, everything so far (prompt + tokens already generated). Say $$L = 100$$ and we're generating token 101.
 
**The keys and values of tokens 1 to 100 haven't changed since the previous step.** Because of the causal mask, a token's $$k$$ and $$v$$ depend only on itself and the tokens *before* it. Adding a new token at the end never changes them. So store them, and only compute $$q, k, v$$ for the **new** token.
 
- **Without a cache:** recompute everything for all $$L$$ tokens: $$L$$ queries × $$L$$ keys, so $$O(L^2)$$ work per generated token.
- **With a cache:** 1 new query × $$L$$ cached keys, so $$O(L)$$ work per generated token.
 
![KV cache: past keys and values are reused, only the new token is computed](/assets/images/llm-basics/attention/kv-cache.svg)
 
The price is memory. Per token, the cache stores $$2 \times n_\text{layers} \times D$$ numbers (a key and a value of size $$D$$ per layer). For Llama 2 7B (32 layers, D = 4096) in fp16: $$2 \times 32 \times 4096 \times 2$$ bytes ≈ **0.5 MB per token**, so a 4096-token chat is 2 GB, for one user. This is why bigger models share keys and values across heads: **multi-query attention** (1 K/V head for all query heads) and **grouped-query attention** (GQA, a few K/V heads; Llama 2 70B uses 8).
 
## Cost, in one line
 
For a sequence of $$L$$ tokens of width $$D$$, attention is $$O(L^2 \cdot D)$$ in time and $$O(L^2)$$ in memory for the score matrix. Double the context, quadruple the attention cost. [FlashAttention](https://arxiv.org/abs/2205.14135) doesn't change the maths, it just never writes the (L, L) matrix to slow GPU memory, computing the softmax block by block.
 
## Practice: TorchCode
 
For the code, instead of a snippet here, I recommend **[TorchCode](https://github.com/duoan/TorchCode)** by [duoan](https://github.com/duoan): "LeetCode for PyTorch".
You implement layers and algorithms from scratch in Jupyter notebooks, and an auto-grader checks them
(`check("attention")` runs the tests, `hint(...)` gives a nudge). Every notebook has an *Open in Colab* badge,
so there's nothing to install. Reference solutions are in `solutions/`; try not to look until you're done.
 
### Suggested order for attention / transformer interviews
 
| Step | Topic | Notebook | Open in Colab |
|---|---|---|---|
| 1 | Softmax (numerically stable) | [02_softmax](https://github.com/duoan/TorchCode/blob/master/templates/02_softmax.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/02_softmax.ipynb) |
| 2 | Single-head scaled dot-product attention | [05_attention](https://github.com/duoan/TorchCode/blob/master/templates/05_attention.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/05_attention.ipynb) |
| 3 | Causal (masked) attention | [09_causal_attention](https://github.com/duoan/TorchCode/blob/master/templates/09_causal_attention.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/09_causal_attention.ipynb) |
| 4 | Multi-head attention | [06_multihead_attention](https://github.com/duoan/TorchCode/blob/master/templates/06_multihead_attention.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/06_multihead_attention.ipynb) |
| 5 | Cross-attention | [23_cross_attention](https://github.com/duoan/TorchCode/blob/master/templates/23_cross_attention.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/23_cross_attention.ipynb) |
| 6 | LayerNorm / RMSNorm | [04_layernorm](https://github.com/duoan/TorchCode/blob/master/templates/04_layernorm.ipynb), [08_rmsnorm](https://github.com/duoan/TorchCode/blob/master/templates/08_rmsnorm.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/04_layernorm.ipynb), [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/08_rmsnorm.ipynb) |
| 7 | Full GPT-2 block | [13_gpt2_block](https://github.com/duoan/TorchCode/blob/master/templates/13_gpt2_block.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/13_gpt2_block.ipynb) |
| 8 | KV cache | [14_kv_cache](https://github.com/duoan/TorchCode/blob/master/templates/14_kv_cache.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/14_kv_cache.ipynb) |
| 9 | RoPE | [24_rope](https://github.com/duoan/TorchCode/blob/master/templates/24_rope.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/24_rope.ipynb) |
| 10 | GQA, sliding window | [10_gqa](https://github.com/duoan/TorchCode/blob/master/templates/10_gqa.ipynb), [11_sliding_window](https://github.com/duoan/TorchCode/blob/master/templates/11_sliding_window.ipynb) | [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/10_gqa.ipynb), [Colab](https://colab.research.google.com/github/duoan/TorchCode/blob/master/templates/11_sliding_window.ipynb) |
 
**Stretch:** [25_flash_attention](https://github.com/duoan/TorchCode/blob/master/templates/25_flash_attention.ipynb),
[12_linear_attention](https://github.com/duoan/TorchCode/blob/master/templates/12_linear_attention.ipynb),
[32_topk_sampling](https://github.com/duoan/TorchCode/blob/master/templates/32_topk_sampling.ipynb).
 
The repo has 41 problems in total (fundamentals, training, inference, LoRA, MoE, BPE, quantization, DPO/GRPO/PPO losses), so it's a good general ML-coding warm-up too.
 
## Test yourself

Interviewers often ask these while you code. Answer out loud before opening.

<details markdown="1">
<summary>theory questions</summary>

- **Why divide by $$\sqrt{d_k}$$?** Dot products have variance $$d_k$$; without scaling the softmax saturates and gradients vanish.
- **Why mask with $$-\infty$$ and not 0?** $$e^0 = 1$$, so a 0 still gives future tokens weight. You need $$-\infty$$ (or a large negative number, e.g. `torch.finfo(dtype).min` in fp16).
- **What if a whole row is masked?** (Happens with left-padding.) Softmax of all $$-\infty$$ is 0/0 = NaN, and it spreads through the batch. Make sure every query sees at least itself, or zero those rows out.
- **Why several heads instead of one big one?** Same cost, but several independent attention patterns.
- **Complexity?** $$O(L^2 d)$$ time, $$O(L^2)$$ memory for the scores.
- **Self- vs cross-attention?** Self: Q, K, V from the same sequence. Cross: Q from the decoder, K and V from the encoder output.
- **Why does attention need positional information?** Without it, attention is permutation-equivariant: shuffle the tokens and the outputs shuffle the same way, so word order is invisible.
- **Why cache K and V but not Q?** Past queries are never used again: only the new token's query looks at the past.
- **MQA / GQA?** Fewer key/value heads than query heads, to shrink the KV cache.
</details>

## In one sentence

Attention is a softmax-weighted average of values, where the weights come from query–key dot products, scaled by $$\sqrt{d_k}$$ and masked so no token sees the future. Multi-head runs several of these in parallel on smaller slices.

← back to [How LLMs work](/demos/how-llms-work/)