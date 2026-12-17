---
title: Decoding, from scratch
date: 2026-12-17
description: Greedy, temperature, top-k, top-p and beam search. Same model, very different text. Code and interview exercises.
---

*Part of [How LLMs work](/demos/how-llms-work/).*

The model gives you a probability distribution over the next token. **Decoding** is how you pick from it. Same weights, very different text: greedy is boring, pure sampling is chaotic, and everything else is a compromise. Keep this split in mind: **the distribution $$\pi_\theta$$** is the model, **the procedure** that picks from it is a choice you make at inference time.

## Greedy: always take the top token

$$y_t = \arg\max_v P_\theta(v \mid y_{<t})$$

Deterministic, fast, and **myopic**: the best token now can lead to a bad sentence later. Open-ended text from greedy decoding also tends to loop ("I think that I think that I think...").

## Temperature: sharpen or flatten

Divide the logits by $$T$$ before the softmax:

$$P_T(v) = \mathrm{softmax}(z / T)_v$$

- $$T = 1$$: the model's own distribution.
- $$T < 1$$: sharper, closer to greedy. $$T \to 0$$ *is* greedy.
- $$T > 1$$: flatter, more diverse, more nonsense.

<h3 class="pink">A tiny worked example</h3>

Logits $$[2, 1, 0.5, 0.1, -1]$$ give probabilities $$[0.56, 0.21, 0.12, 0.08, 0.03]$$. With $$T = 0.5$$ (logits doubled) the top token goes from 56% to about 83% of samples. With $$T = 2$$ the distribution gets much flatter.

## Top-k and top-p: cut the tail

Sampling from the full distribution means occasionally picking one of the thousands of junk tokens in the long tail. Two fixes:

- **Top-k**: keep only the $$k$$ most likely tokens, renormalise, sample. Simple, but $$k$$ is fixed: too many options when the model is sure, too few when it isn't.
- **Top-p** (nucleus sampling, [Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)): keep the **smallest set of tokens whose probabilities add up to at least $$p$$**. When the model is confident, that's 1 or 2 tokens; when it's unsure, many. Adapts automatically, which is why it's the default almost everywhere ($$p = 0.9$$ or $$0.95$$).

With the probabilities above and $$p = 0.8$$: 0.56 → 0.76 → 0.89, so we keep the first **three** tokens and drop the last two.

```python
import torch

def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: (V,) for the next position. Returns one token id."""
    if temperature == 0:
        return int(logits.argmax())                      # greedy
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[-1]       # k-th largest logit
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, idx = logits.sort(descending=True)
        probs = sorted_logits.softmax(-1)
        cum = probs.cumsum(-1)
        # drop a token if the ones BEFORE it already reach p
        remove = cum - probs > top_p
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, idx, sorted_logits)
    return int(torch.multinomial(logits.softmax(-1), 1))
```

The `cum - probs > top_p` line is the subtle one: it always keeps the token that **crosses** the threshold, and always keeps at least one token. Sampling 2,000 times from the example above with `top_p=0.8` only ever returned the first three tokens.

## Beam search: keep several candidates alive

Instead of committing to one token at a time, keep the **$$b$$ best partial sequences** (the beam). At each step, extend every beam with every possible next token, score each candidate by its total log-probability, and keep the top $$b$$. Finished sequences (that produced the end token) are set aside.

![Beam search finds a better sequence than greedy](/assets/images/decoding/beam-search.svg)

In the toy example, greedy picks "the" (0.5) and then the best it can do is "mat" (0.4): total 0.20. Beam search with $$b = 2$$ also keeps "a" (0.4), whose best continuation "cat" has 0.9: total **0.36**.

```python
def beam_search(next_log_probs, bos, eos, beam_size=2, max_len=10, alpha=0.0):
    """
    next_log_probs(seq) -> dict {token: log_prob} for the next token.
    alpha > 0 turns on length normalisation: score / len**alpha.
    """
    beams = [([bos], 0.0)]                       # (sequence, total log-prob)
    finished = []
    for _ in range(max_len):
        candidates = []
        for seq, score in beams:
            for tok, lp in next_log_probs(seq).items():
                candidates.append((seq + [tok], score + lp))   # log-probs ADD
        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for seq, score in candidates:
            if seq[-1] == eos:
                # done: set aside, doesn't use a slot
                finished.append((seq, score))
            else:
                beams.append((seq, score))
            if len(beams) == beam_size:
                break
        if not beams:
            break
    # unfinished ones still count at max_len
    finished += beams
    norm = lambda c: c[1] / (len(c[0]) - 1) ** alpha
    return max(finished, key=norm)
```

Run it on the toy model from the figure: greedy returns "the mat" with probability 0.20, `beam_search(..., beam_size=2)` returns "a cat" with 0.36.

**Length normalisation.** Every extra token multiplies the probability by something below 1 (adds a negative log-prob), so raw beam search **prefers short answers**. Dividing the score by $$\text{length}^\alpha$$ (with $$\alpha$$ around 0.6 to 1) fixes that.

**When to use it:** low-entropy tasks with one right answer (translation, summarisation, speech recognition). For open-ended chat it produces bland, repetitive text, so chat models sample instead.

## Beyond: search at test time

**Lookahead search** (like Monte Carlo Tree Search) scores simulated continuations, often with a value or reward model, before committing to a token. It's the decoding-time cousin of reasoning models. [DeepSeek-R1](/demos/deepseek-r1/) tried MCTS and dropped it: the space of text is too big. The cheap version that does work: **sample N answers and pick one**, by majority vote (self-consistency) or with a reward model (best-of-N). That's also exactly what [GRPO](/demos/grpo/) does during training: sample a group, compare.

## Interview exercises

**1. Implement greedy decoding** given `model(ids) -> logits (L, V)`, a prompt, `max_new_tokens` and an `eos_id`.

<details markdown="1">
<summary>solution</summary>

```python
def greedy_generate(model, ids, max_new_tokens, eos_id):
    for _ in range(max_new_tokens):
        # only the last position predicts the next token
        logits = model(ids)[-1]
        nxt = int(logits.argmax())
        ids = ids + [nxt]
        if nxt == eos_id:
            break
    return ids
```

Follow-ups: this recomputes the whole sequence each step, $$O(L^2)$$ attention per token. Mention the [KV cache](/demos/attention/).
</details>

**2. Implement temperature + top-k + top-p sampling.** What should happen with `temperature=0`?

<details markdown="1">
<summary>solution</summary>

`sample_next` above. With `temperature=0` you'd divide by zero, so special-case it to argmax. Order matters: temperature first, then truncation, then softmax and sample. Check that top-p always keeps at least one token.
</details>

**3. Implement beam search** with a beam size, an end token and a maximum length.

<details markdown="1">
<summary>solution</summary>

`beam_search` above. What interviewers look for: adding **log**-probs (not multiplying probs, which underflows), keeping only the top $$b$$ after expanding **all** beams (not top $$b$$ per beam), handling finished sequences separately, and returning something sensible if nothing finishes. Batched GPU versions use a (b, V) score matrix and one `topk` over the flattened b×V candidates.
</details>

**4. Why does beam search prefer short sequences, and how do you fix it?**

<details markdown="1">
<summary>answer</summary>

Each token adds a negative log-prob, so longer sequences have lower total scores. Normalise by length: score / len^α. (GNMT-style papers use a slightly fancier penalty, same idea.)
</details>

**5. Quick-fire questions.**

<details markdown="1">
<summary>answers</summary>

- *Beam size 1 is...?* Greedy.
- *Does a larger beam always give better text?* No. It gives higher model probability, which for open-ended text often means shorter, blander, more repetitive outputs.
- *Top-k vs top-p?* Fixed number of candidates vs fixed probability mass. Top-p adapts to the model's confidence.
- *Which decoding for RL training?* Sampling (temperature around 1), because RL needs exploration: different answers to compare.
- *Which for evaluating a maths model?* Often greedy or low temperature for pass@1, or many samples + majority vote.
</details>

## In one sentence

The model gives a distribution; greedy takes the top token, sampling (with temperature, top-k, top-p) trades quality for diversity, and beam search keeps several candidates to find higher-probability sequences.

← back to [How LLMs work](/demos/how-llms-work/)