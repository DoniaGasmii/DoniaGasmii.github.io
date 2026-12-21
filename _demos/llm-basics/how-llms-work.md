---
title: How LLMs work 
date: 2026-12-17
description: Tokens, attention, the LM head, cross-entropy, masks, KL and the RL framing. Everything you need before post-training.
---

This page is the "previously on..." before the [post-training guide](/demos/post-training/). No RL background needed. If you know what a loss, a gradient and a probability are, and can read a bit of PyTorch, you're good.

It goes fast but doesn't skip steps. The parts that come up in coding interviews (attention, tokenization, decoding, quantization) have their own pages with exercises, linked along the way.

## TL;DR (for gen z)

- Text becomes **tokens** (numbers), tokens become **vectors**.
- A stack of **transformer blocks** mixes those vectors: **attention** lets each token look at earlier tokens, an **MLP** processes each token on its own.
- The **LM head** turns the last vector into a score for every word in the vocabulary; **softmax** turns scores into probabilities for the next token.
- Training = make the real next token more likely (**cross-entropy**). That's it, at every position, for trillions of tokens.
- Generating = pick a token, append it, repeat (**decoding**).

![The forward pass of a decoder-only LLM](/assets/images/llm-basics/how-llms-work/forward-pass.svg)
<p class="caption">One forward pass, from text to "what comes next". Shapes on the right.</p>

## 1. Tokens

Models don't read letters or words, they read **token ids**: integers from a fixed vocabulary of subword pieces. "unbelievable" might become `un` + `believ` + `able`. Common words are one token, rare words get split, and nothing is ever "unknown" because you can always fall back to single bytes.

Vocabulary sizes: about 50k for GPT-2, 32k for Llama 2, 128k for Llama 3. The algorithm behind most of them is **BPE** → [BPE, from scratch](/demos/bpe/) (with interview exercises).

## 2. Embeddings

Each token id indexes a row of an **embedding matrix** of shape (V, d): vocabulary size × hidden size. So `[40, 2497, 257]` becomes three vectors of size d (4096 for Llama 2 7B).

Attention on its own doesn't know word order ("dog bites man" = "man bites dog"), so we add **position** information. Older models added a learned position vector; modern ones (Llama, Qwen) use **RoPE**, which rotates the query and key vectors by an angle that depends on the position, so attention scores end up depending on the *distance* between tokens.

## 3. Attention (the one idea to really get)

Each token produces three vectors from its embedding, through three learned matrices:

- a **query** $$q$$: "what am I looking for?"
- a **key** $$k$$: "what do I contain?"
- a **value** $$v$$: "what do I hand over if you pick me?"

A token compares its query with every key (dot product), turns the scores into weights with a softmax, and takes the weighted average of the values:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)\,V$$

In plain words: every token builds its new vector as a mix of the other tokens' values, weighted by how relevant they look. The $$\sqrt{d_k}$$ keeps the scores from getting huge (which would make the softmax spiky and the gradients tiny). $$M$$ is the **causal mask**: $$-\infty$$ for future positions, so a token can't look ahead.

![Causal attention mask](/assets/images/llm-basics/how-llms-work/causal-mask.svg)

**Multi-head** attention runs several smaller attentions in parallel (Llama 2 7B: 32 heads of size 128), each free to look for different things: one head tracks the previous word, another the subject of the sentence, and so on. Then it concatenates the results.

Full derivation, multi-head code, KV cache and interview exercises → [Attention Layers](/demos/attention/).

## 4. The transformer block

A block is two sub-layers, each wrapped in a **residual connection** ($$x + f(x)$$, so information and gradients can skip through) and a **normalisation**:

1. **Attention**: mixes information *across* positions.
2. **MLP** (feed-forward network): processes each position *on its own*. Usually 4× wider than d inside. This is where a lot of "knowledge" is stored, and the part that [MoE](/demos/moe/) splits into experts.

Stack N of them (32 for Llama 2 7B, 80 for the 70B). Modern recipes tweak the details: normalise *before* each sub-layer (pre-norm), use **RMSNorm** instead of LayerNorm, **SwiGLU** in the MLP, and RoPE for positions. Same skeleton as 2017.

## 5. Three families of transformers

![Encoder-only, encoder-decoder, decoder-only](/assets/images/llm-basics/how-llms-work/architectures.svg)

The difference is mostly **which mask the attention uses**:

- **Encoder-only** (BERT): every token sees every token. Great for understanding (classification, embeddings, search), bad at generating.
- **Encoder-decoder** (the original [Transformer](https://arxiv.org/abs/1706.03762), T5): the encoder reads the input with full attention; the decoder writes the output causally and looks at the encoder through **cross-attention**. Natural for translation.
- **Decoder-only** (GPT, Llama, Qwen, Claude...): one causal stack. Input and output are just one long sequence. Simplest to scale, one training objective for everything, so it won.

Everything in the post-training guide assumes decoder-only.

## 6. The LM head and log-probabilities

The last block outputs one hidden vector per position. The **LM head** is a linear layer from d to V, giving **logits** $$z$$: one score per vocabulary token. Softmax turns them into a distribution:

$$P_\theta(x_t \mid x_{<t}) = \mathrm{softmax}(z^{(t)})_{x_t} = \frac{e^{z^{(t)}_{x_t}}}{\sum_j e^{z^{(t)}_j}}$$

A whole sequence's probability is the product over positions (chain rule), and in log space the product becomes a sum:

$$\log P_\theta(x) = \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})$$

We always work with **log-probs**: products of thousands of small numbers underflow to 0, sums don't, and sums are nicer to differentiate. The same backbone can carry a different head: a [reward model](/demos/rlhf/) is the same transformer with a head that outputs one number instead of V.

## 7. Training: cross-entropy is just "make the right token likely"

At each position the target is a one-hot vector on the true next token, so cross-entropy collapses to one term:

$$\mathcal{L}_{\text{LM}}(\theta) = -\,\mathbb{E}_{x \sim \mathcal{D}}\Big[\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})\Big]$$

This is the **negative log-likelihood**. "Predict the next token" is ordinary supervised learning: the label is just the next token in the text. Every position is trained in parallel in one forward pass, which is why the causal mask matters.

Here's the function you'll write a hundred times in post-training code: the log-probability of an answer given a prompt.

```python
def sequence_log_probs(logits, input_ids, completion_mask):
    # logits: (B, L, V)   input_ids, completion_mask: (B, L)
    # position t predicts token t+1
    logits = logits[:, :-1, :]
    # so shift the targets left by one
    labels = input_ids[:, 1:]
    mask = completion_mask[:, 1:].float()         # and the mask with them
    log_probs = logits.log_softmax(dim=-1)        # (B, L-1, V)
    # (B, L-1)
    token_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    # (B,) = log p(answer | prompt)
    return (token_lp * mask).sum(dim=-1)
```

The **one-token shift** is the autoregressive idea made literal. Get it wrong by one and everything still runs, the loss still goes down, and the model learns nonsense. Welcome to LLM debugging.

### Three masks that get mixed up

| Mask | Shape | Job | Who touches it |
| --- | --- | --- | --- |
| Causal mask | (L, L) | no looking at future tokens | built into the model |
| Attention / padding mask | (B, L) | ignore padding in a batch of different lengths | the data collator |
| Completion / loss mask | (B, L) | 1 only on answer tokens: prompt and padding give no loss | you, in SFT/DPO/RL code |

Wrong completion mask = training on the prompt (wasted gradient) or on padding (training on noise). Silent bugs, very common.

## 8. The training loop

Every stage, pretraining included, repeats the same step:

$$\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}(\theta)$$

In practice with **AdamW** (Adam with momentum, per-parameter step sizes and decoupled weight decay), a learning-rate **schedule** (warmup then decay; the schedule matters as much as the rate), mixed precision (bf16), and gradient clipping. Pretraining is measured in tokens (trillions), fine-tuning in steps or epochs.

The point for post-training: **the optimiser doesn't change**. What changes between pretraining, SFT, DPO and RL is the data, the masks, the loss, and whether the model generates its own training data.

## 9. Generating text

Generation is a loop: run the model, get the next-token distribution, **pick** a token, append it, repeat until an end token. The model gives you a distribution $$\pi_\theta$$; the **decoding procedure** (greedy, sampling with temperature, top-k, top-p, beam search) decides how to pick from it. Same weights, very different text → [Decoding, from scratch](/demos/decoding/).

Two practical things:

- **KV cache**: keys and values of past tokens don't change, so store them instead of recomputing. Each new token then costs one row of attention instead of the whole sequence. It's also what eats GPU memory in long chats.
- **Generation is the slow part** of RL for LLMs: sampling thousands of long answers costs far more than the gradient step.

Making the model smaller and faster to serve is **quantization** → [Quantization, from scratch](/demos/quantization/).

## 10. The probability toolbox for post-training

Three small tools show up on every post-training page.

**Entropy**: how spread out a distribution is.

$$H(p) = -\sum_x p(x) \log p(x)$$

High entropy = the model is unsure / diverse; low = confident. RL tends to *lower* entropy, sometimes too much (the model stops exploring).

**KL divergence**: how different distribution $$p$$ is from $$q$$.

$$\mathrm{KL}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} \;\ge 0$$

It's 0 only when $$p = q$$, and it's **not symmetric**. With $$p = (0.9, 0.1)$$ and $$q = (0.5, 0.5)$$: $$\mathrm{KL}(p\|q) \approx 0.37$$ but $$\mathrm{KL}(q\|p) \approx 0.51$$. Post-training uses $$\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$$ as a leash: stay close to the model you started from. For LLMs we can't sum over all possible answers, so we estimate it from samples: $$\log \pi_\theta(y) - \log \pi_{\text{ref}}(y)$$ for sampled $$y$$.

**Sigmoid and pairwise likelihood**: to turn "A is better than B" into a probability, compare two scores:

$$P(A \succ B) = \sigma(r_A - r_B) = \frac{1}{1 + e^{-(r_A - r_B)}}$$

That's the **Bradley–Terry** model. It's behind the reward model loss in [RLHF](/demos/rlhf/) and the whole of [DPO](/demos/dpo/).

## 11. The RL framing (in five lines)

To apply RL, we describe generation as a **Markov decision process**:

- **State** $$s_t$$: the prompt plus the tokens generated so far.
- **Action** $$a_t$$: the next token. The **policy** $$\pi_\theta(a_t \mid s_t)$$ is the LLM.
- **Transition**: deterministic, just append the token.
- **Reward**: usually one number at the very end (a reward model's score, or "is the answer correct?").

The **goal of RL** is to maximise the expected reward of the answers the model itself generates:

$$\max_\theta\; \mathbb{E}_{x \sim \mathcal{D},\; y \sim \pi_\theta(\cdot \mid x)}\big[ r(x, y) \big]$$

The catch compared to supervised learning: the data comes from the model, so the data changes as the model learns. That's where all the RL machinery ([PPO](/demos/ppo/), [GRPO](/demos/grpo/)) comes from.

## Tensor shapes cheat sheet

| Tensor | Shape | Llama 2 7B |
| --- | --- | --- |
| input ids | (B, L) | L up to 4096 |
| embeddings / hidden states | (B, L, d) | d = 4096 |
| Q, K, V per head | (B, h, L, d_head) | h = 32, d_head = 128 |
| attention scores | (B, h, L, L) | the memory hog |
| MLP hidden | (B, L, d_ff) | d_ff = 11008 |
| logits | (B, L, V) | V = 32000 |

## Where to go next

- [3Blue1Brown, "Attention in transformers"](https://www.youtube.com/watch?v=eMlx5fFNoYc). The best visual intuition.
- [Andrej Karpathy, "Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY). Code a small GPT from an empty file in two hours.
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (Jay Alammar). Pictures for every step.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017). Figure 1 is the architecture everyone redraws (including me, above).

Ready? → [LLM post-training, the map](/demos/post-training/).

## That's it hihi

If you remember one sentence: **an LLM is a stack of attention + MLP blocks trained to make the next token likely, and everything else is details about masks, shapes and how you pick the next token.**