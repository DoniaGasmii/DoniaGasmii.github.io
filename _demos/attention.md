---
title: Attention Layers
date: 2026-12-17
description: Scaled dot-product attention, the causal mask, multi-head attention and the KV cache, plus where to practise coding them for interviews.
---

*Part of [How LLMs work](/demos/how-llms-work/). This one shows up in ML coding interviews constantly, so at the end I point you to a good place to practise the code.*

## The idea in a couple sentences

Each token asks a question (**query**), advertises what it contains (**key**), and carries some content (**value**). A token's new representation is an average of everyone's values, weighted by how well its query matches their keys. That's it. A soft, learned lookup table.

## The formula, very simple

![Queries, keys and values for one token](/assets/images/attention/qkv.png)
<p class="caption">The whole thing for one token (token 2): its query is compared with every key, the scores go through a softmax, and the weights average the values. This picture skips the causal mask; with it, token 2 would only see tokens 1 and 2 (also there's a typo: it's a weighted average of the values*, not of the keys, that gives the output embedding of token 2).</p>

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)\,V$$

- $$Q, K, V$$ have shape (L, $$d_k$$): one row per token. They come from the same input $$X$$ through three learned matrices: $$Q = XW_Q$$, $$K = XW_K$$, $$V = XW_V$$.
- $$QK^\top$$ is (L, L): entry $$(i, j)$$ = how much token $$i$$ wants to look at token $$j$$.
- **Why divide by $$\sqrt{d_k}$$?** If the entries of $$q$$ and $$k$$ have variance 1, their dot product has variance $$d_k$$. Big scores make the softmax nearly one-hot, and then gradients almost vanish. Dividing by $$\sqrt{d_k}$$ brings the variance back to 1.
- $$M$$ is the **causal mask**: 0 where $$j \le i$$, $$-\infty$$ where $$j > i$$. After softmax, $$e^{-\infty} = 0$$, so future tokens get exactly zero weight.
- Softmax is taken **over each row** (over keys), so each token's weights sum to 1.
- Multiply by $$V$$: each output row is a weighted average of value rows.

![The causal mask on a 6-token sentence](/assets/images/attention/causal-mask.svg)
<p class="caption">The attention matrix after the causal mask and softmax. Row = the token doing the looking, column = the token being looked at. Everything above the diagonal is the future: its score is set to −∞, so its weight is 0.</p>

<h3 class="pink">A tiny worked example</h3>

One query, three keys, $$d_k = 4$$ (so $$\sqrt{d_k} = 2$$). Say the dot products $$q \cdot k_j$$ are $$[4, 2, 0]$$.

- Scale: $$[2, 1, 0]$$.
- Softmax: $$e^2, e^1, e^0 = 7.39, 2.72, 1$$, sum 11.1, so weights $$\approx [0.67, 0.24, 0.09]$$.
- Output: $$0.67\,v_1 + 0.24\,v_2 + 0.09\,v_3$$.

Without the scaling, the softmax of $$[4, 2, 0]$$ would be $$[0.87, 0.12, 0.02]$$: already much spikier, and it gets worse as $$d_k$$ grows.

## Multi-head attention

One attention pattern is limiting: a token might want to look at the previous word (grammar) and at a noun far back (meaning) at the same time. So instead of one big attention, we run **h smaller ones in parallel**.

![Multi-head attention: split, attend, concatenate, project](/assets/images/attention/multi-head.svg)

- Split the model width $$D$$ into $$h$$ heads of size $$d_\text{head} = D/h$$ (GPT-2 small: 12 heads × 64 = 768).
- Each head has its own $$W_Q, W_K, W_V$$, so each learns its own idea of "relevant".
- Each head runs the formula above on its own, the outputs are concatenated back to (L, D), and a final matrix $$W_O$$ mixes them:

$$\mathrm{MultiHead}(X) = \mathrm{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O$$

Same cost as one head of width $$D$$, but $$h$$ different attention patterns. In code it's just a reshape: (B, L, D) → (B, h, L, $$d_\text{head}$$), attention, and back.

## The KV cache

When generating token 101, the keys and values of tokens 1 to 100 are the same as they were at step 100 (causal mask: the past never sees the future). So store them, and only compute $$q, k, v$$ for the **new** token. Each step then costs $$O(L)$$ instead of $$O(L^2)$$.

![KV cache: past keys and values are reused, only the new token is computed](/assets/images/attention/kv-cache.svg)

The price is memory. Per token, the cache stores $$2 \times n_\text{layers} \times d$$ numbers. For Llama 2 7B (32 layers, d = 4096) in fp16: $$2 \times 32 \times 4096 \times 2$$ bytes ≈ **0.5 MB per token**, so a 4096-token chat is 2 GB, for one user. This is why bigger models share keys and values across heads: **multi-query attention** (1 K/V head for all query heads) and **grouped-query attention** (GQA, a few K/V heads; Llama 2 70B uses 8).

## Cost, in one line

Attention is $$O(L^2 \cdot d)$$ in time and $$O(L^2)$$ in memory for the score matrix. Double the context, quadruple the attention cost. [FlashAttention](https://arxiv.org/abs/2205.14135) doesn't change the maths, it just never writes the (L, L) matrix to slow GPU memory, computing the softmax block by block.

## Practice: TorchCode

For the code, instead of a snippet here, I recommend **[TorchCode](https://github.com/duoan/TorchCode)** by [duoan](https://github.com/duoan): "LeetCode for PyTorch".
You implement layers and algorithms from scratch in Jupyter notebooks, and an auto-grader checks them
(`check("attention")` runs the tests, `hint(...)` gives a nudge). Every notebook has an *Open in Colab* badge,
so there's nothing to install. Reference solutions are in `solutions/`; try not to look until you're done.

### Suggested order for attention / transformer interviews

| Step | Topic | Notebook |
|---|---|---|
| 1 | Softmax (numerically stable) | [02_softmax](https://github.com/duoan/TorchCode/blob/main/templates/02_softmax.ipynb) |
| 2 | Single-head scaled dot-product attention | [05_attention](https://github.com/duoan/TorchCode/blob/main/templates/05_attention.ipynb) |
| 3 | Causal (masked) attention | [09_causal_attention](https://github.com/duoan/TorchCode/blob/main/templates/09_causal_attention.ipynb) |
| 4 | Multi-head attention | [06_multihead_attention](https://github.com/duoan/TorchCode/blob/main/templates/06_multihead_attention.ipynb) |
| 5 | Cross-attention | [23_cross_attention](https://github.com/duoan/TorchCode/blob/main/templates/23_cross_attention.ipynb) |
| 6 | LayerNorm / RMSNorm | [04_layernorm](https://github.com/duoan/TorchCode/blob/main/templates/04_layernorm.ipynb), [08_rmsnorm](https://github.com/duoan/TorchCode/blob/main/templates/08_rmsnorm.ipynb) |
| 7 | Full GPT-2 block | [13_gpt2_block](https://github.com/duoan/TorchCode/blob/main/templates/13_gpt2_block.ipynb) |
| 8 | KV cache | [14_kv_cache](https://github.com/duoan/TorchCode/blob/main/templates/14_kv_cache.ipynb) |
| 9 | RoPE | [24_rope](https://github.com/duoan/TorchCode/blob/main/templates/24_rope.ipynb) |
| 10 | GQA, sliding window | [10_gqa](https://github.com/duoan/TorchCode/blob/main/templates/10_gqa.ipynb), [11_sliding_window](https://github.com/duoan/TorchCode/blob/main/templates/11_sliding_window.ipynb) |

**Stretch:** [25_flash_attention](https://github.com/duoan/TorchCode/blob/main/templates/25_flash_attention.ipynb),
[12_linear_attention](https://github.com/duoan/TorchCode/blob/main/templates/12_linear_attention.ipynb),
[32_topk_sampling](https://github.com/duoan/TorchCode/blob/main/templates/32_topk_sampling.ipynb).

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