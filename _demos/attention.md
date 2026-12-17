---
title: Attention Layers
date: 2026-12-17
description: Scaled dot-product attention, the causal mask, multi-head attention and the KV cache, with code and interview exercises.
---

*Part of [How LLMs work](/demos/how-llms-work/). This one shows up in ML coding interviews constantly, so I included code.*

## The idea in a couple sentences

Each token asks a question (**query**), advertises what it contains (**key**), and carries some content (**value**). A token's new representation is an average of everyone's values, weighted by how well its query matches their keys. That's it. A soft, learned lookup table.

## The formula, very simple

![Queries, keys and values for one token](/assets/images/attention/qkv.png)
<p class="caption">The whole thing for one token (token 2): its query is compared with every key, the scores go through a softmax, and the weights average the values. This picture skips the causal mask; with it, token 2 would only see tokens 1 and 2 (also there´s a typo: weighted average of the values* not of the keys to obtain output embedding of token 2).</p>

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)\,V$$

- $$Q, K, V$$ have shape (L, $$d_k$$): one row per token. They come from the same input $$X$$ through three learned matrices: $$Q = XW_Q$$, $$K = XW_K$$, $$V = XW_V$$.
- $$QK^\top$$ is (L, L): entry $$(i, j)$$ = how much token $$i$$ wants to look at token $$j$$.
- **Why divide by $$\sqrt{d_k}$$?** If the entries of $$q$$ and $$k$$ have variance 1, their dot product has variance $$d_k$$. Big scores make the softmax nearly one-hot, and then gradients almost vanish. Dividing by $$\sqrt{d_k}$$ brings the variance back to 1.
- $$M$$ is the **causal mask**: 0 where $$j \le i$$, $$-\infty$$ where $$j > i$$. After softmax, $$e^{-\infty} = 0$$, so future tokens get exactly zero weight.
- Softmax is taken **over each row** (over keys), so each token's weights sum to 1.
- Multiply by $$V$$: each output row is a weighted average of value rows.

<h3 class="pink">A tiny worked example</h3>

One query, three keys, $$d_k = 4$$ (so $$\sqrt{d_k} = 2$$). Say the dot products $$q \cdot k_j$$ are $$[4, 2, 0]$$.

- Scale: $$[2, 1, 0]$$.
- Softmax: $$e^2, e^1, e^0 = 7.39, 2.72, 1$$, sum 11.1, so weights $$\approx [0.67, 0.24, 0.09]$$.
- Output: $$0.67\,v_1 + 0.24\,v_2 + 0.09\,v_3$$.

Without the scaling, the softmax of $$[4, 2, 0]$$ would be $$[0.87, 0.12, 0.02]$$: already much spikier, and it gets worse as $$d_k$$ grows.


## The KV cache

When generating token 101, the keys and values of tokens 1 to 100 are the same as they were at step 100 (causal mask: the past never sees the future). So store them, and only compute $$q, k, v$$ for the **new** token. Each step then costs $$O(L)$$ instead of $$O(L^2)$$.

In the code above, run the prompt once with an empty `kv_cache = {}`, then feed one token at a time with the same dict. The outputs are identical to running the full sequence (I tested it).

The price is memory. Per token, the cache stores $$2 \times n_\text{layers} \times d$$ numbers. For Llama 2 7B (32 layers, d = 4096) in fp16: $$2 \times 32 \times 4096 \times 2$$ bytes ≈ **0.5 MB per token**, so a 4096-token chat is 2 GB, for one user. This is why bigger models share keys and values across heads: **multi-query attention** (1 K/V head for all query heads) and **grouped-query attention** (GQA, a few K/V heads; Llama 2 70B uses 8).

## Cost, in one line

Attention is $$O(L^2 \cdot d)$$ in time and $$O(L^2)$$ in memory for the score matrix. Double the context, quadruple the attention cost. [FlashAttention](https://arxiv.org/abs/2205.14135) doesn't change the maths, it just never writes the (L, L) matrix to slow GPU memory, computing the softmax block by block.

## Practice: TorchCode

For hands-on practice, this time I didn´t  **[TorchCode](https://github.com/duoan/TorchCode)** by [duoan](https://github.com/duoan): "LeetCode for PyTorch".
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

### Beyond attention
The repo has 41 problems covering fundamentals (ReLU, cross-entropy, conv2d…), training (Adam, cosine LR,
gradient accumulation), inference (beam search, speculative decoding), and advanced topics (BPE, INT8
quantization, LoRA, MoE, DPO/GRPO/PPO losses). It's a good general ML-coding warm-up.

**How to practise:** do each notebook from a blank cell under a timer, saying the tensor shapes out loud,
then redo it a few days later without hints.

## Interview exercises

Try each one before opening the solution. Time yourself: these should take 5 to 15 minutes each.

**1. Implement scaled dot-product attention with an optional mask.** Inputs `q, k, v` of shape (B, L, d) and a boolean mask of shape (L, L) where `True` means "block". No loops.

<details markdown="1">
<summary>solution</summary>

```python
def sdpa(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])   # (B, L, L)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    return scores.softmax(dim=-1) @ v
```

Things interviewers check: the transpose is on the **last two** dims (not `.T`, which reverses all dims), the softmax is over `dim=-1` (keys), and you scale before masking/softmax.
</details>

**2. Build the causal mask without a loop.** What's wrong with using 0 instead of $$-\infty$$?

<details markdown="1">
<summary>solution</summary>

```python
# True above the diagonal
mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
```

Setting blocked scores to 0 doesn't block anything: $$e^0 = 1$$, so future tokens still get weight. You need $$-\infty$$ (or a very negative number like `-1e9`, or `torch.finfo(dtype).min` in fp16) so the softmax gives exactly (or nearly) zero.
</details>

**3. What happens if a whole row is masked?** (It happens with left-padding.)

<details markdown="1">
<summary>solution</summary>

Softmax of all $$-\infty$$ is $$0/0$$ = NaN, and NaNs spread through the whole batch. Fixes: make sure every query can see at least itself, use a large negative number instead of $$-\infty$$, or zero out those rows after the softmax. This is why padding masks and causal masks have to be combined carefully.
</details>

**4. Implement multi-head attention from `x` of shape (B, L, D).** Focus on the reshapes.

<details markdown="1">
<summary>solution</summary>

See the class above. The key lines:

```python
q = q.view(B, L, h, D // h).transpose(1, 2)    # (B, h, L, d_head)
...
y = y.transpose(1, 2).reshape(B, L, D)         # back to (B, L, D)
```

Common bug: `q.view(B, h, L, D // h)` directly. The shapes match but it scrambles tokens and heads together, because the head dimension lives inside D, next to the features, not next to the batch.
</details>

**5. Add a KV cache and prove it's correct.**

<details markdown="1">
<summary>solution</summary>

Concatenate new keys/values to the cached ones along the sequence dim (dim=2 for (B, h, L, d_head)), store them back, and make sure the causal mask handles Lq ≠ Lk (the `diagonal=Lk - Lq + 1` trick). Test:

```python
cache = {}
outs = [mha(x[:, :3], cache)]                  # the prompt, in one go
for t in range(3, x.shape[1]):
    outs.append(mha(x[:, t:t+1], cache))       # then one token at a time
assert torch.allclose(torch.cat(outs, dim=1), mha(x), atol=1e-6)
```
</details>

**6. Quick-fire questions** (answer out loud):

<details markdown="1">
<summary>answers</summary>

- *Complexity?* $$O(L^2 d)$$ time, $$O(L^2)$$ memory for scores.
- *Why multiple heads instead of one big one?* Same cost, but several independent weighting patterns instead of one.
- *Self- vs cross-attention?* Self: Q, K, V from the same sequence. Cross: Q from the decoder, K and V from the encoder output.
- *Why does attention need positional information?* Without it, attention is permutation-equivariant: shuffle the tokens and the outputs shuffle the same way. Word order would be invisible.
- *MQA / GQA?* Fewer key/value heads than query heads, to shrink the KV cache.
</details>

## In one sentence

Attention is a softmax-weighted average of values, where the weights come from query–key dot products, scaled by $$\sqrt{d_k}$$ and masked so no token sees the future.

← back to [How LLMs work](/demos/how-llms-work/)