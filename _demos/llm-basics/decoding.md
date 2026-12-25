---
title: Decoding
date: 2026-12-17
description: Greedy, temperature, top-k, top-p and beam search. Same model, very different text. Code and interview questions.
---

*Part of [How LLMs work](/demos/how-llms-work/).*

The model gives you a probability distribution over the next token. **Decoding** is how you pick from it. Given the same weights, different decoding choices give very different text: **greedy** (always take the most likely token) is predictable but tends to repeat itself, **pure sampling** (draw the next token at random from the full distribution, rare tokens included) is diverse but can drift into nonsense, and everything else is a compromise between the two. Keep this split in mind: **the distribution $$\pi_\theta$$** is the model, **the procedure** that picks from it is a choice you make at inference time.

![The model gives a distribution; decoding picks from it](/assets/images/llm-basics/decoding/model-vs-decoding.svg)

## Greedy: always take the top token

$$y_t = \arg\max_v P_\theta(v \mid y_{<t})$$

Deterministic, fast, and **myopic**: the best token now can lead to a bad sentence later. Open-ended text from greedy decoding also tends to loop ("I think that I think that I think...").

```python
# model: list of n token ids -> logits of shape (n, vocab_size),
# where row i scores every candidate for token i+1
def greedy_generate(model, ids, max_new_tokens, eos_id):
    ids = list(ids)                      # copy, so the caller's list is left alone
    for _ in range(max_new_tokens):
        logits = model(ids)[-1]          # last row = guess for the token after the end
        nxt = int(logits.argmax())       # argmax gives a 0-d tensor; int() makes it a plain id
        ids.append(nxt)
        if nxt == eos_id:
            break
    return ids
```

Why only the last row? A causal LM is trained so that row $$i$$ predicts token $$i+1$$, for every position at once (that's how one sentence gives $$n$$ training examples). At inference the earlier rows only re-predict tokens we already have, so we throw them away. Why compute them at all? The cheap last step (turning hidden states into logits) can be skipped for them, and real inference code does skip it. The expensive part can't: at every layer, the last token attends to the keys and values of all earlier tokens, so their hidden states have to be computed too.

That also shows the waste: every step reruns the model on the whole sequence to use one row. Real implementations keep a [KV cache](/demos/attention/#the-kv-cache): run the prompt once, then feed only the newest token, reading past keys and values from the cache. The loop barely changes (the model's interface does: it now takes and returns the cache):

```python
def greedy_generate_cached(model, ids, max_new_tokens, eos_id):
    ids = list(ids)
    logits, cache = model(ids, cache=None)           # whole prompt once: fills the cache
    for _ in range(max_new_tokens):
        nxt = int(logits[-1].argmax())
        ids.append(nxt)
        if nxt == eos_id:
            break
        logits, cache = model([nxt], cache=cache)    # only the new token
    return ids
```

## Temperature: sharpen or flatten

Divide the logits by $$T$$ before the softmax:

$$P_T(v) = \mathrm{softmax}(z / T)_v$$

- $$T = 1$$: the model's own distribution.
- $$T < 1$$: sharper, closer to greedy.
- $$T > 1$$: flatter, more diverse, more nonsense.

**Why does $$T \to 0$$ give greedy?** Dividing by a small $$T$$ stretches the gaps between logits: with $$T = 0.01$$, logits 2 and 1 become 200 and 100. Softmax exponentiates, so a gap of 100 means the top token gets about $$e^{100}$$ times more weight than the next one: all the probability lands on the top token, which is exactly greedy. (The other extreme, $$T \to \infty$$, divides every logit down to almost 0, so all tokens get the same probability: uniform random.) In code, dividing by 0 crashes, so either special-case $$T = 0$$ as `argmax`, or divide by a tiny number instead (as in the code below).

<h3 class="pink">A tiny worked example</h3>

![The same logits at four temperatures](/assets/images/llm-basics/decoding/temperature.svg)

## Top-k and top-p: cut the tail

Sampling from the full distribution means occasionally picking one of the thousands of junk tokens in the long tail. Two fixes:

- **Top-k**: keep only the $$k$$ most likely tokens, renormalise, sample. Simple, but $$k$$ is fixed: too many options when the model is sure, too few when it isn't.
- **Top-p** (nucleus sampling, [Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)): keep the **smallest set of tokens whose probabilities add up to at least $$p$$**. When the model is confident, that's 1 or 2 tokens; when it's unsure, many. Adapts automatically, which is why it's the default almost everywhere ($$p = 0.9$$ or $$0.95$$).

```python
import torch

def sample_top_k_top_p(logits, top_k=0, top_p=1.0, temperature=1.0):
    # logits: 1-D tensor, one score per token, index = token id
    # tiny T instead of 0, which acts like greedy. Or, to be explicit:
    #   if temperature == 0:
    #       return int(logits.argmax())
    logits = logits / max(temperature, 1e-8)        # a new tensor: the caller's logits stay untouched
    if top_k > 0:
        top_k_val = logits.topk(top_k).values[-1]     # k-th largest logit
        logits[logits < top_k_val] = float('-inf')    # drop the rest
    if top_p < 1.0:
        # sorted_idx[j] = token id of the j-th most likely token
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)  # dim=-1: along the last axis (the vocabulary)
        cumsum = torch.cumsum(probs, dim=-1)          # running total
        mask = (cumsum - probs) > top_p               # tokens BEFORE already reach p
        logits[sorted_idx[mask]] = float('-inf')      # sorted positions -> token ids
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()        # draw index i with probability probs[i]

# Demo
logits = torch.tensor([1.0, 5.0, 2.0, 0.5])
print('top_k=1:', sample_top_k_top_p(logits, top_k=1))     # top_k=1: 1
print('top_p=0.5:', sample_top_k_top_p(logits, top_p=0.5))  # top_p=0.5: 1 (token 1 alone has 93%)
```

**Why `cumsum - probs`?** A token is needed only if the tokens ranked above it don't reach $$p$$ yet. `cumsum - probs` is exactly the probability of the tokens *before* each one. With probabilities 0.6, 0.3, 0.1 and $$p = 0.5$$: `cumsum` is 0.6, 0.9, 1.0, so "before" is 0, 0.6, 0.9, and the mask drops the last two. The tempting `cumsum > p` would drop all three, including the token that gets us past $$p$$.

## Beam search: keep several candidates alive

Instead of committing to one token at a time, keep the **$$b$$ best partial sequences** (the beam). At each step, extend every beam with every possible next token, score each candidate by its total log-probability, and keep the top $$b$$. Finished sequences (that produced the end token) are set aside.

![Beam search finds a better sequence than greedy](/assets/images/llm-basics/decoding/beam-search.svg)

```python
import torch

def beam_search(log_prob_fn, start_token, max_len, beam_width, eos_token):
    beams = [(0.0, [start_token])]               # (total log-prob, sequence)
    completed = []
    for _ in range(max_len):
        candidates = []
        for score, seq in beams:
            if seq[-1] == eos_token:             # finished: set aside
                completed.append((score, seq))
                continue
            log_probs = log_prob_fn(torch.tensor(seq))
            # only the top beam_width of each beam can make the global top
            topk_lp, topk_idx = log_probs.topk(beam_width)
            for j in range(beam_width):
                # log-probs ADD (= probabilities multiply)
                candidates.append((score + topk_lp[j].item(), seq + [topk_idx[j].item()]))
        if not candidates:                       # every beam has finished
            break
        candidates.sort(key=lambda x: x[0], reverse=True)
        beams = candidates[:beam_width]          # keep the best overall
    all_seqs = completed + beams                 # unfinished ones count at max_len
    all_seqs.sort(key=lambda x: x[0], reverse=True)
    return all_seqs[0][1]

# Demo
def simple_fn(tokens):
    lp = torch.full((5,), -10.0)
    lp[min(len(tokens), 4)] = 0.0
    return lp
seq = beam_search(simple_fn, start_token=0, max_len=5, beam_width=2, eos_token=4)
print('Sequence:', seq)        # Sequence: [0, 1, 2, 3, 4]
```

**Length normalisation.** Every extra token adds a negative log-prob, so raw beam search **prefers short answers**. The usual fix (not in the code above) is to divide the total by the length:

$$\text{score}(y) = \frac{1}{\lvert y \rvert^{\alpha}} \sum_{t=1}^{\lvert y \rvert} \log P(y_t \mid y_{<t}, x)$$

With $$\alpha = 0$$ it's the raw sum; with $$\alpha = 1$$ it's the average log-prob per token. People usually pick $$\alpha$$ between 0.6 and 1.

<h3 class="pink">A tiny worked example</h3>

| Answer | Token probabilities | Raw sum | Per token ($$\alpha = 1$$) |
| --- | --- | --- | --- |
| "Yes." (2 tokens) | 0.5, 0.9 | −0.80 | −0.40 |
| "Yes, because the sky is blue." (7 tokens) | 0.8 each | −1.56 | **−0.22** |

The raw sum picks the short answer, even though every token of the long one is more confident. Per token, the long one wins.

**When to use it:** low-entropy tasks with one right answer (translation, summarisation, speech recognition). There, "most probable" and "correct" are almost the same thing.

For open-ended chat it backfires. Beam search hunts for the single most probable sequence, but in open-ended text the probability is spread over many good, different answers, each one fairly unlikely on its own. What scores highest is the generic answer every token agrees on ("That's a great question. It depends on many factors."), and once a phrase repeats, repeating it again becomes even more likely, so it loops. Human text isn't the most probable text: it keeps picking slightly surprising tokens. That's why chat models sample instead.

## Beyond: search at test time

**Lookahead search** thinks a few moves ahead, like chess: before picking a token, it continues the text a bit for several candidates and lets a reward or value model judge which future looks best (MCTS is the AlphaGo version). [DeepSeek-R1](/demos/deepseek-r1/) tried it and dropped it: with 100k+ possible tokens at every step, the tree explodes. What works instead is simpler: **sample N full answers and pick one**, by majority vote (self-consistency) or with a reward model (best-of-N). [GRPO](/demos/grpo/) does the same during training (sample a group, compare), but uses the comparison to update the model.

**A side note from my own research.** I worked on another branching method, **entropy-adaptive branching**, with a different goal: not a better answer, but measuring how *uncertain* the model is. The usual way samples many full answers and checks whether they mean the same thing, which is expensive. Instead, generation branches only where the model hesitates (high next-token entropy) and shares everything before that point, so you get the diversity you need for an uncertainty measure at a fraction of the cost. Code and details on [my GitHub](https://github.com/DoniaGasmii/cost-aware-semantic-uncertainty-llm). It's a research project I'll keep developing, so if it sounds interesting to you, don't hesitate to reach out!

## Quick-fire interview questions

<details markdown="1">
<summary>answers</summary>

- *Beam size 1 is...?* Greedy.
- *Does temperature change which token greedy picks?* No. Dividing every logit by the same positive T keeps their order, so the argmax stays the same. T only changes how *sampling* spreads its bets.
- *Why does greedy loop?* Once a phrase has appeared, the model finds repeating it a bit more likely, and greedy always takes the most likely option, so the loop feeds itself.
- *Top-k vs top-p?* A fixed number of candidates vs a fixed amount of probability. Top-p adapts: 1 or 2 tokens when the model is sure, many when it isn't.
- *Does a larger beam always give better text?* No. It finds more *probable* text, which for open-ended text often means shorter, blander, more repetitive.
- *Why does beam search need length normalisation?* Each token adds a negative log-prob, so shorter sequences win by default.
- *Which decoding for RL training (e.g. GRPO)?* Sampling at T ≈ 1: RL needs different answers to the same prompt to compare, which greedy and beam search can't give.
- *Which for evaluating a maths model?* Greedy (or low T) for pass@1, or many samples + majority vote, which is more accurate because wrong answers rarely agree with each other.
- *Is the "best" decoding part of the model?* No. The weights give the distribution; decoding is a separate choice made at inference time, and it can change results as much as a training trick.
</details>

## In one sentence

The model gives a distribution; greedy takes the top token, sampling (with temperature, top-k, top-p) trades quality for diversity, and beam search keeps several candidates to find higher-probability sequences.

← back to [How LLMs work](/demos/how-llms-work/)