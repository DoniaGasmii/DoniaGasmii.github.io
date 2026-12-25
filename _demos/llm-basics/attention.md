---
title: Attention Layers
date: 2026-12-17
description: Queries, keys and values, the causal mask, multi-head attention and the KV cache, as a cheat sheet for 3Blue1Brown's video, plus where to practise coding them for interviews.
---

*Part of [How LLMs work](/demos/how-llms-work/).*

**Watch this first:** [3Blue1Brown, *Attention in transformers, step-by-step*](https://www.youtube.com/watch?v=eMlx5fFNoYc) (26 min). Grant Sanderson explains and visualises attention better than any text can. Use this page as the cheat sheet for that video: the same ideas, plus the shapes, the numbers and the questions interviewers ask.

## The idea in a couple sentences

Each token starts as an embedding: a vector that says what the token is, but not what it means *here* ("bank" of a river or of money?). Attention lets every token look at the other tokens and pull in what it needs. Each token asks a question (**query**), advertises what it contains (**key**), and carries some content to hand over (**value**). A token's update is an average of everyone's values, weighted by how well its query matches their keys: a soft, learned lookup table.

## Queries, keys and values

Notation used on the whole page:

- $$L$$ = number of tokens in the sequence.
- $$D$$ = size of each token's embedding (the model width): 4096 in Llama 2 7B, 12,288 in GPT-3.
- $$X$$ = the embeddings stacked as rows, shape (L, D).

Three learned matrices turn every token into a query, a key and a value:

$$Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V$$

$$W_Q$$, $$W_K$$ and $$W_V$$ have shape ($$D$$, $$d_k$$), so $$Q$$, $$K$$, $$V$$ have shape ($$L$$, $$d_k$$). $$d_k$$ is the size of a query (and a key, and a value): a design choice, much smaller than $$D$$. It's 128 in both Llama 2 and GPT-3 (why that size: see [multi-head](#multi-head-attention)).

![X times W_Q gives Q](/assets/images/llm-basics/attention/qkv-shapes.svg)

Two things to notice:

- **The same weights for every token.** $$W_Q$$ has one row per *embedding dimension*, not one per token. "cat" and "fish" go through exactly the same $$W_Q$$; only their embeddings differ. The only per-token weights in the whole model are the embedding table (and the output layer).
- **No token talks to another yet.** Row $$i$$ of $$Q$$ depends only on row $$i$$ of $$X$$. The mixing happens in the next step.

## The formula

![Queries, keys and values for one token](/assets/images/llm-basics/attention/qkv.png)
<p class="caption">The whole thing for one token (token 2): its query is compared with every key, the scores go through a softmax, and the weights average the values. (The picture calls the number of tokens n; on this page it's L.)</p>

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)\,V$$

1. **Scores, $$QK^\top$$**, shape (L, L). Entry $$(i, j) = q_i \cdot k_j$$: how well token $$i$$'s query matches token $$j$$'s key, i.e. how relevant token $$j$$ is to token $$i$$.
2. **Scale** by $$1/\sqrt{d_k}$$ (why: below).
3. **Mask** with $$M$$, so no token looks at the future (below).
4. **Softmax** over the keys, for each query: each token's weights are positive and sum to 1.
5. **Multiply by $$V$$**: token $$i$$'s output is $$\sum_j w_{ij}\, v_j$$, a weighted average of the values.

![Attention scores for a 6-token sentence](/assets/images/llm-basics/attention/scores.svg)
<p class="caption">Scores for a 6-token sentence (made-up numbers, already divided by √d_k). Drawn the way 3Blue1Brown draws it: one column per query, one row per key. In the formula and in code it's the other way round (row i of QKᵀ is token i's query), which is why the softmax is written <code>softmax(scores, dim=-1)</code>.</p>

<h3 class="pink">Why divide by √d<sub>k</sub>?</h3>

**Softmax only cares about differences between scores.** The ratio of two weights is

$$\frac{w_1}{w_2} = \frac{e^{s_1}}{e^{s_2}} = e^{\,s_1 - s_2}$$

Adding the same number to every score changes nothing. But multiplying every score by 2 doubles every difference, and squares every ratio. So scaling the scores does change the result: smaller scores give a softer softmax, bigger scores a spikier one.

**And scores grow with $$d_k$$.** $$q \cdot k$$ is a sum of $$d_k$$ products. If the entries have mean 0 and variance 1, the sum has variance $$d_k$$, so typical scores are around $$\pm\sqrt{d_k}$$: about ±11 for $$d_k = 128$$. A difference of 10 between two scores is a ratio of $$e^{10} \approx 22{,}000$$, so the softmax is basically one-hot. A one-hot softmax barely changes when you nudge a score, so the gradients almost vanish and the model can't learn where to look. Dividing by $$\sqrt{d_k}$$ brings the variance back to 1, whatever the head size.

**A tiny example.** One query, three keys, $$d_k = 4$$ (so $$\sqrt{d_k} = 2$$), dot products $$[4, 2, 0]$$.

- Scaled: $$[2, 1, 0]$$. Softmax: $$e^2, e^1, e^0 = 7.39, 2.72, 1$$, sum 11.1, so weights $$\approx [0.67, 0.24, 0.09]$$. Output: $$0.67\,v_1 + 0.24\,v_2 + 0.09\,v_3$$.
- Not scaled: softmax of $$[4, 2, 0]$$ is $$[0.87, 0.12, 0.02]$$. Same order, but the gaps are twice as big, so it's already much spikier, and it gets worse as $$d_k$$ grows.

<h3 class="pink">The causal mask: no peeking at the future</h3>

An LLM is trained to predict the next token. During training it reads a whole text at once and makes a prediction at **every** position: from token 1 predict token 2, from tokens 1–2 predict token 3, and so on. A text of L tokens gives L training examples in one pass.

That only works if position $$i$$ can't see the tokens after it. Otherwise predicting token $$i+1$$ is trivial (just copy it), the model learns nothing useful, and it falls apart at generation time, where the future doesn't exist yet.

The **causal mask** $$M$$ prevents this: $$M_{ij} = 0$$ if $$j \le i$$ (the past and the token itself), $$-\infty$$ if $$j > i$$ (the future). It's added *before* the softmax: $$e^{-\infty} = 0$$, so future tokens get exactly zero weight, and the remaining weights still sum to 1.

![The causal mask on the same sentence](/assets/images/llm-basics/attention/causal-mask.svg)
<p class="caption">The same scores after the mask and the softmax. Every cell below the diagonal is a key in the future of its query, so its weight is 0. "hungry" can no longer look ahead at "cat"; instead "cat" looks back at "hungry".</p>

**This is also why transformers train so fast.** An RNN, the model before transformers, reads a text one token at a time, each step waiting for the previous one. A transformer handles all L positions at once, in a few big matrix multiplications, which is exactly what GPUs are good at. That parallelism over tokens is what made training on trillions of tokens possible in reasonable time.

## What comes out, and where the learning happens

**The output is an update to each token.** For each token, attention outputs a vector of size $$D$$ (after the output matrix $$W_O$$, see multi-head below), and it's *added* to the token's embedding: $$x_i \leftarrow x_i + \Delta x_i$$. After that, "cat" doesn't just mean *cat*: it means *the cat that is hungry, the one doing the eating*. The embedding has soaked up meaning from its context.

**A transformer is a stack of blocks.** Each block is attention (tokens exchange information) followed by an MLP (each token is processed on its own; no talking). Llama 2 7B stacks 32 blocks, GPT-3 96. At the end, the vector of the last token is turned into probabilities for the next token.

**Attention is only about a third of the weights.** Per block, attention has four D×D matrices (the Q, K, V and output projections, all heads together): $$4D^2$$ weights. The MLP has about $$8D^2$$ (GPT-3: D → 4D → D; Llama 2 uses three matrices with a hidden size of 11,008).

| Model | Attention | MLPs | Total |
|---|---|---|---|
| GPT-3 | ≈ 58B (1/3) | ≈ 116B (2/3) | 175B |
| Llama 2 7B | ≈ 2.1B (1/3) | ≈ 4.3B (2/3) | 6.7B |

**Training vs inference.**

- **Training:** gradient descent on the next-token loss, over a huge corpus, updates *everything* together: the embedding table, $$W_Q, W_K, W_V, W_O$$ and the MLPs. What is learned is the weights. The context-aware vectors are never stored: they're recomputed for every input.
- **Inference:** all weights are frozen. A token's embedding is looked up, then refined by the same shared weights as every other token. What changes from one sentence to another is the context, and so the result.

## Multi-head attention

**Why one head isn't enough.** One head gives each token *one* set of attention weights: one column of the matrix above, a single probability distribution over the other tokens. But a token often needs several things at once. In "the cat sat on the mat because *it*", the token *it* needs the noun it refers to (*cat*) and also the word just before it (*because*), which says what comes next. One softmax has to squeeze both into one blend, and their values get averaged together. The original paper says it directly: "with a single attention head, averaging inhibits this".

**The fix: several smaller heads in parallel.** Run $$h$$ attentions (**heads**) side by side, each with its own $$W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$$ and its own softmax. To keep the cost the same, split the width between them: each head gets $$d_\text{head} = D/h$$.

- Llama 2 7B: 4096 = 32 heads × 128. GPT-3: 12,288 = 96 heads × 128. GPT-2 small: 768 = 12 heads × 64.
- That's where the $$d_k = 128$$ from earlier comes from: it's the size of one head.

![Multi-head attention: split, attend, concatenate, project](/assets/images/llm-basics/attention/multi-head.svg)

Step by step, for an input $$X$$ of shape (L, D):

1. **Project, per head.** Head $$i$$ has matrices of shape ($$D$$, $$d_\text{head}$$), so its own $$Q, K, V$$, each (L, $$d_\text{head}$$). Each head learns its own idea of "relevant".
2. **Attend, per head.** Each head runs the formula above on its own: its own (L, L) weights, its own output (L, $$d_\text{head}$$).
3. **Concatenate.** Put the $$h$$ outputs side by side: $$h \times d_\text{head} = D$$ columns, back to (L, D).
4. **Mix with $$W_O$$.** A last learned matrix $$W_O$$, shape (D, D), mixes the heads together and gives the update $$\Delta x$$.

$$\mathrm{MultiHead}(X) = \mathrm{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O, \qquad \text{head}_i = \mathrm{Attention}(XW_Q^{(i)}, XW_K^{(i)}, XW_V^{(i)})$$

**Same cost as one big head, so why split?** Not for speed: one big head is one big matrix multiplication, just as parallel. The gain is $$h$$ different attention patterns instead of one. A single wide head can compute finer match scores, but it still ends with one softmax, so one distribution per token. With $$h$$ heads, one can track the previous word while another finds the subject of the verb. In the original paper, at equal compute, one head was 0.9 BLEU worse than the best setting (8 heads). Too many heads hurt as well, because each one becomes too narrow.

**The value side is low rank.** This is how 3Blue1Brown presents values. Follow one head's path from a token to the update it contributes: $$W_V^{(i)}$$ takes it from $$D$$ down to 128 ("value down"), then head $$i$$'s 128 rows of $$W_O$$ take it from 128 back up to $$D$$ ("value up"). Together they form a D×D map, stored as two thin matrices. For Llama 2 7B that's 2 × 4096 × 128 ≈ 1M weights instead of 4096² ≈ 16.8M. And it's cheaper to *use* too: multiplying by two thin matrices takes fewer operations than multiplying by one big one. The price is expressiveness: one head's map has rank at most 128. Together, the 32 heads have as many weights as one full D×D map would, but as 32 independent pieces.

<h3 class="pink">In code: all heads at once, no loop</h3>

First, **batch**: to keep the GPU busy, we process several independent sequences together. $$B$$ is how many. Inputs become (B, L, D) instead of (L, D), and every operation is simply applied to each sequence.

**One big multiplication for all heads.** Put the per-head matrices $$W_Q^{(1)}, \dots, W_Q^{(h)}$$ side by side and you get one (D, D) matrix $$W_Q$$. So $$XW_Q$$ computes every head's queries at once: its first $$d_\text{head}$$ columns are head 1's queries, the next ones head 2's, and so on. A reshape then separates the heads:

![All heads' queries in one multiplication, then reshape](/assets/images/llm-basics/attention/heads-reshape.svg)

A small example: $$B = 2$$ sentences of $$L = 6$$ tokens, $$D = 8$$, $$h = 2$$ heads, so $$d_\text{head} = 4$$.

```python
q = x @ W_q                       # (2, 6, 8)     all heads' queries; columns 0-3 = head 1, 4-7 = head 2
q = q.view(2, 6, 2, 4)            # (2, 6, 2, 4)  split the last dim into (head, d_head)
q = q.transpose(1, 2)             # (2, 2, 6, 4)  for each sentence and head: a (6, 4) query matrix
# same for k and v, then attention on all 2 × 2 = 4 (sentence, head) pairs at once:
scores = q @ k.transpose(-2, -1) / 4**0.5        # (2, 2, 6, 6)
out = softmax(scores + mask, dim=-1) @ v          # (2, 2, 6, 4)
out = out.transpose(1, 2).reshape(2, 6, 8)        # (2, 6, 8)     = concatenating the heads
out = out @ W_o                                   # mix the heads
```

Matrix multiplication in PyTorch treats all leading dimensions as batch dimensions, so the head dimension behaves like a second batch: the GPU runs $$B \times h$$ small attentions in parallel.

## The KV cache

An LLM generates one token at a time: run the model, take the last token's output, pick the next token, append it, repeat. First the whole prompt is processed at once, in parallel, like in training (the **prefill**). Then comes one step per new token (the **decode** phase). Say there are 100 tokens so far and we're generating token 101.

**What does one step need?** Only the output of the newest token, since it predicts the next one. To get it, the newest token's query is compared with the keys of all tokens, and their values are averaged. So, in every layer, we need: the **new query**, and the **keys and values of every token**.

**Old keys and values never change, thanks to the causal mask.** In layer 1, $$k_j = x_j W_K$$ is just token $$j$$'s embedding times a matrix, so it's fixed, mask or no mask. But from layer 2 on, $$x_j$$ isn't the raw embedding anymore: it's the output of the layer below, which mixed in other tokens. With the causal mask, token $$j$$ only ever mixed in tokens 1 to $$j$$, so its vectors in every layer are final as soon as it's processed. Appending token 101 can't change them. So we store them (the **cache**) and only compute $$q, k, v$$ for the new token. Without the mask (like BERT, where every token sees the whole text), token 5 would also look at token 101, so every key and value from layer 2 up would change at every step, and there would be nothing to reuse.

**Why not cache the queries too?** They never change either, but they're never used again. A query only serves to compute its own token's output, and the old tokens' outputs are already computed: what they contributed is already stored in the next layer's cached keys and values.

![KV cache: past keys and values are reused, only the new token is computed](/assets/images/llm-basics/attention/kv-cache.svg)

**The price is memory.** Per token, the cache stores a key and a value of size $$D$$ in every layer: $$2 \times n_\text{layers} \times D$$ numbers. For Llama 2 7B (32 layers, D = 4096) in fp16 (2 bytes): $$2 \times 32 \times 4096 \times 2$$ bytes ≈ **0.5 MB per token**, so a 4096-token chat takes 2 GB, for one user. That's why bigger models share keys and values across heads: **multi-query attention** (MQA: 1 key/value head for all query heads) and **grouped-query attention** (GQA: a few key/value heads, each shared by a group of query heads). Llama 2 70B has 64 query heads but only 8 key/value heads, so its cache is 8× smaller.

## Cost

Where the $$L^2$$ comes from: every token is compared with every token ($$L \times L$$ scores), and each comparison is a dot product of length $$d_\text{head}$$, in each of the $$h$$ heads: $$L^2 \times d_\text{head} \times h = L^2 D$$.

| Per layer | Time | Memory |
|---|---|---|
| A whole sequence at once (training, prefill) | $$O(L^2 D)$$ | $$O(L^2)$$ per head, for the score matrix |
| One new token, with the KV cache | $$O(L D)$$: 1 query × L keys | the cache: $$O(L D)$$, growing with every token |
| One new token, without the cache | $$O(L^2 D)$$: redo the whole sequence | |

- **Double the context, quadruple the attention cost.** The projections and MLPs only grow linearly with L ($$O(L D^2)$$), so they dominate for short texts. The $$L^2$$ part takes over once the context is several times longer than $$D$$.
- **Generating a whole answer** of L tokens costs $$O(L^2 D)$$ in total with the cache, and $$O(L^3 D)$$ without.
- **[FlashAttention](https://arxiv.org/abs/2205.14135)** doesn't change the maths or the $$O(L^2 D)$$ time. It computes the softmax block by block and never writes the (L, L) matrix to slow GPU memory, so the memory drops to $$O(L)$$ and it runs much faster in practice.

## Practice: TorchCode

For the code, I recommend **[TorchCode](https://github.com/duoan/TorchCode)** by [duoan](https://github.com/duoan): "LeetCode for PyTorch".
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

## Test yourself

<details markdown="1">
<summary>theory questions</summary>

**What does attention output, intuitively?** For each token, a weighted average of the values of the tokens it can see, mixed by $$W_O$$ into an update of size $$D$$. The update is added to the token's vector, so after the layer each token carries information from its context ("cat" becomes "the hungry cat that ate").

---

**Why divide by $$\sqrt{d_k}$$?** $$q \cdot k$$ is a sum of $$d_k$$ products, so with unit-variance entries it has variance $$d_k$$. Softmax depends on the *differences* between scores ($$w_1/w_2 = e^{s_1 - s_2}$$), so bigger scores mean a spikier softmax. For large $$d_k$$ it becomes nearly one-hot, its gradient is almost zero, and training stalls. Dividing by $$\sqrt{d_k}$$ brings the variance back to 1, so the softmax sharpness doesn't depend on the head size.

---

**Why mask with $$-\infty$$ and not 0?** The mask is added to the scores *before* the softmax, and $$e^0 = 1$$, so a 0 would still give future tokens weight. $$e^{-\infty} = 0$$ removes them, and the softmax renormalises over the allowed tokens so the weights still sum to 1. (Zeroing the weights *after* the softmax would break that sum.) In practice you use $$-\infty$$ or the most negative number of the dtype, `torch.finfo(dtype).min`.

---

**Why a causal mask at all?** Training predicts the next token at every position in one pass. Without the mask, position $$i$$ could see token $$i+1$$ and just copy it: the loss would be near zero and the model would learn nothing usable for generation, where the future isn't there.

---

**What if a whole row is masked?** It happens with padding, e.g. a padding query with every key masked. The softmax of all $$-\infty$$ is 0/0 = NaN, and the NaN spreads through the following layers and the loss. Make sure every query can see at least one key (with a causal mask it always sees itself), or set those rows to zero.

---

**Why several heads instead of one big one?** At the same cost (each head has width $$D/h$$), you get $$h$$ independent softmaxes, so $$h$$ different attention patterns (previous token, subject of the verb, matching bracket...) instead of one blurred average. In the original paper, one head was 0.9 BLEU worse than 8 at the same compute; too many heads also hurt, because each gets too narrow.

---

**What's the complexity?** $$O(L^2 D)$$ time and $$O(L^2)$$ memory (per head) for the scores, because every token is compared with every token. The projections and MLP cost $$O(L D^2)$$, so for short contexts they dominate; for long contexts the $$L^2$$ term does. FlashAttention keeps the time but brings memory down to $$O(L)$$ by never storing the score matrix.

---

**Self- vs cross-attention?** Self-attention: Q, K and V all come from the same sequence. Cross-attention: Q comes from one sequence and K, V from another, e.g. in translation, the decoder's queries look at the encoder's output, or in image models, text tokens look at image features. The shapes change: scores are ($$L_q$$, $$L_{kv}$$), not square.

---

**Why does attention need positional information?** Attention itself has no idea of order: shuffle the input tokens and the outputs come out shuffled the same way (it's permutation-equivariant). "dog bites man" and "man bites dog" would look the same. So position is injected, either added to the embeddings (learned or sinusoidal positions, GPT-2) or by rotating queries and keys according to their position (RoPE, Llama).

---

**Why cache K and V but not Q?** Each new token needs the keys and values of every previous token, in every layer, and thanks to the causal mask those never change, so they're computed once and stored. Old queries never change either, but they're never needed again: only the newest token's query looks at the past.

---

**Can you use a KV cache with BERT?** Not in the same way. BERT has no causal mask: every token sees every other token, so adding a token changes the keys and values of all tokens from layer 2 up. Nothing stays valid from one step to the next.

---

**How big is the KV cache?** $$2 \times n_\text{layers} \times D$$ numbers per token (a key and a value per layer), times bytes per number, times tokens, times users. Llama 2 7B in fp16: about 0.5 MB per token, 2 GB for a 4096-token chat. At long contexts and large batches it can be bigger than the model itself, which is why serving is often memory-bound.

---

**MQA / GQA?** Fewer key/value heads than query heads, to shrink the KV cache (and the memory reads at every decode step). MQA: one K/V head shared by all query heads; smallest cache, but some quality loss. GQA: a few K/V heads, each shared by a group of query heads (Llama 2 70B: 8 K/V heads for 64 query heads, an 8× smaller cache); almost the quality of full multi-head.

---

**What fraction of a model's weights is attention?** About a third in GPT-3 and Llama 2 7B: per block, attention has $$4D^2$$ weights (Q, K, V, O) and the MLP about $$8D^2$$. With GQA the attention share drops further, since K and V get smaller.
</details>

## In one sentence

Attention is a softmax-weighted average of values, where the weights come from query–key dot products, scaled by $$\sqrt{d_k}$$ and masked so no token sees the future. Multi-head runs several of these in parallel on smaller slices, and the KV cache reuses past keys and values so each new token costs $$O(L)$$ instead of $$O(L^2)$$.

← back to [How LLMs work](/demos/how-llms-work/)
