---
title: Sampling without replacement
date: 2026-12-20
description: Picking k distinct items fairly. Partial Fisher–Yates, reservoir sampling for streams of unknown length, and weighted sampling with random keys.
---

## The idea

*With* replacement, you put the ball back and it can come out again. *Without* replacement, each item comes out at most once. We want it **fair**: every set of $$k$$ items equally likely, so each item is picked with probability $$k/n$$.

In ML: shuffling into minibatches each epoch, train/val splits, negative sampling, subsampling a dataset that doesn't fit in memory, and picking $$k$$ distinct tokens or candidates from a distribution.

## Naive: draw and reject duplicates

Fine when $$k \ll n$$. Bad when $$k$$ is close to $$n$$: the last few picks keep hitting items you already have (picking all $$n$$ this way takes about $$n \ln n$$ draws).

## Partial Fisher–Yates: exactly k steps

Walk through the first $$k$$ positions. At position $$i$$, pick a random position $$j$$ from $$i$$ to the end and swap. The front of the array is "chosen", the rest is "still available".

![Partial Fisher–Yates picking 3 of 6](/assets/images/algorithms/sampling-without-replacement/fisher-yates.svg)

```python
import random

def sample(items, k):
    a = list(items)
    for i in range(k):
        j = random.randrange(i, len(a))   # from the not-yet-chosen part
        a[i], a[j] = a[j], a[i]           # move it into the chosen part
    return a[:k]
```

$$O(k)$$ time after the copy. With $$k = n$$ it's a full, uniform shuffle. If $$n$$ is huge and $$k$$ small, store only the swapped positions in a dict to use $$O(k)$$ memory.

Built in: `random.sample(items, k)`, `np.random.default_rng().choice(n, k, replace=False)`, `torch.randperm(n)[:k]`.

## Reservoir sampling: one pass, n unknown

For a stream or a file too big to load: keep $$k$$ items. The $$i$$-th item (counting from 1) gets in with probability $$k/i$$, replacing a random slot.

![Reservoir sampling with k = 2](/assets/images/algorithms/sampling-without-replacement/reservoir.svg)

```python
def reservoir_sample(stream, k):
    reservoir = []
    for i, x in enumerate(stream):    # i = 0, 1, 2, ...
        if i < k:
            reservoir.append(x)       # fill up first
        else:
            j = random.randrange(i + 1)
            if j < k:                 # probability k / (i + 1)
                reservoir[j] = x      # evict a random slot
    return reservoir
```

**Why it's fair.** Item $$i$$ gets in with probability $$k/i$$. Each later item $$t$$ kicks it out with probability $$\tfrac{k}{t}\cdot\tfrac{1}{k} = \tfrac1t$$, so it survives with $$\tfrac{t-1}{t}$$. Multiply, and everything cancels:

$$\frac{k}{i}\cdot\frac{i}{i+1}\cdot\frac{i+1}{i+2}\cdots\frac{n-1}{n} = \frac{k}{n}$$

## Weighted: some items matter more

Give each item a random key $$u^{1/w}$$, with $$u$$ uniform in (0, 1) and $$w$$ its weight, and keep the $$k$$ largest keys (Efraimidis–Spirakis). Heavier items tend to get bigger keys. It's the same as picking one item proportionally to weight, removing it, and repeating. It's also the idea behind the **Gumbel-top-k** trick for sampling $$k$$ distinct tokens.

```python
import heapq

def weighted_sample(items, weights, k):
    keys = [random.random() ** (1 / w) for w in weights]
    top = heapq.nlargest(k, range(len(items)), key=lambda i: keys[i])
    return [items[i] for i in top]
```

It works on streams too: keep a size-$$k$$ heap of the best keys seen so far. Built in: `torch.multinomial(weights, k, replacement=False)`.

## In one sentence

Swap random picks into the front of the array (Fisher–Yates); if you can't see all the items, let the $$i$$-th one in with probability $$k/i$$ (reservoir); for weights, keep the top $$k$$ of $$u^{1/w}$$.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Why is partial Fisher–Yates uniform?* Each step picks uniformly among the items not chosen yet, so every ordered sequence of $$k$$ distinct items has probability $$\tfrac{1}{n(n-1)\cdots(n-k+1)}$$.
- *Pick one random node from a linked list of unknown length, in one pass?* Reservoir with $$k = 1$$: keep the $$i$$-th node with probability $$1/i$$.
- *Reservoir sampling on 100 machines?* Give every item a uniform random key and keep the $$k$$ smallest on each machine, then take the $$k$$ smallest of those.
- *Is "random key, keep top k" uniform without weights?* Yes: with i.i.d. keys every set of $$k$$ is equally likely to hold the top-$$k$$. That's the weighted version with all $$w = 1$$.
- *Weighted without replacement: is item i included with probability proportional to $$w_i$$?* No, only the first pick is proportional. With $$k > 1$$, a very heavy item ends up included with probability close to 1, however much heavier it is.
- *Why reshuffle every epoch instead of once?* So the model sees different batch combinations each pass, which gives less correlated gradients and less overfitting to a fixed order.
- *`randperm` vs `multinomial`?* `randperm(n)[:k]` is uniform; `multinomial(w, k, replacement=False)` is weighted.

</details>
