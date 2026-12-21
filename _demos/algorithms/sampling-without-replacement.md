---
title: Sampling without replacement
date: 2026-12-20
description: Picking k distinct items fairly. Partial Fisher–Yates, reservoir sampling for streams of unknown length, and weighted sampling with random keys.
---

## The idea

Working with a whole population is often slow and costly, and sometimes we can't even access all of it. So we use **sampling**: select a subset of units, and use it to estimate the characteristics of the whole population. For that to work, the sample should be representative, meaning it keeps roughly the same proportions as the population.

There are two ways to draw it:

- **With replacement**: each unit goes back after being drawn, so we might select the same one more than once. The draws are **independent**: one draw doesn't affect the next.
- **Without replacement**: a drawn unit stays out, so each one is selected at most once. The draws are **dependent**: each one changes what's left for the next.

This page is about sampling **without** replacement: picking $$k$$ different units out of $$n$$. We want the pick to be **fair**, meaning every possible sample has the same chance of being chosen.

For example, picking 2 units out of A, B, C, D gives 6 possible samples: AB, AC, AD, BC, BD, CD. Fair means each has probability 1/6. A is in 3 of them, so it gets picked with probability 3/6 = 1/2. In general, each unit is picked with probability $$k/n$$ (here 2/4).

In ML it is used all the time: 

![Four uses in ML: minibatches, train/validation split, subsampling a huge file, picking distinct candidates](/assets/images/algorithms/sampling-without-replacement/why-it-matters.svg)

## Naive: draw and reject duplicates

Draw a random item; if you already have it, draw again. Fine when $$k \ll n$$, because repeats are rare. Bad when $$k$$ is close to $$n$$, because the last few picks keep hitting items you already have.

```python
import random

def naive_sample(items, k):
    chosen = set()                         # positions already picked
    while len(chosen) < k:
        j = random.randrange(len(items))   # may be a duplicate
        chosen.add(j)                      # a set ignores duplicates
    return [items[j] for j in chosen]
```

**How bad?** Say we want all $$n$$ items. When $$m$$ are still missing, a draw finds a new one with probability $$m/n$$, so it takes $$n/m$$ draws on average (like a die: a 6 has probability 1/6, so it takes 6 rolls on average). The first item takes $$n/n = 1$$ draw, the second $$n/(n-1)$$, and the last one $$n/1 = n$$. Add them all up:

$$\frac{n}{n} + \frac{n}{n-1} + \cdots + \frac{n}{1} = n\left(1 + \frac12 + \cdots + \frac1n\right) \approx n \ln n$$

For $$n = 100$$, the exact sum is about 519 draws, to get just 100 items.

## Partial Fisher–Yates: exactly k steps

The naive way wastes draws on duplicates. Can we skip the duplicate check altogether? Yes: only draw from the items we haven't chosen yet. Then every draw is new, and $$k$$ items take exactly $$k$$ draws.

To do that, keep the chosen items at the front of the array. Walk through the first $$k$$ positions. At position $$i$$, pick a random position $$j$$ from $$i$$ to the end and swap. The front of the array is "chosen", the rest is "still available".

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

**Time:** the copy takes $$n$$ steps and the loop takes $$k$$, so $$O(n + k)$$, which is just $$O(n)$$ since $$k \le n$$. **Space:** $$O(n)$$, because of the copy.

With $$k = n$$, you get a full, uniform shuffle.

**When $$k$$ is much smaller than $$n$$**, copying everything to pick a few items is wasteful. Do the same swaps, but store only the positions that changed, in a dict:

```python
def sample_no_copy(items, k):
    n = len(items)
    moved = {}                           # position -> index of the item now there
    out = []
    for i in range(k):
        j = random.randrange(i, n)
        out.append(items[moved.get(j, j)])   # not in the dict = never moved
        moved[j] = moved.get(i, i)           # item at i takes the freed place
    return out
```

Now both time and space are $$O(k)$$.

**In practice**, use a library. They don't all do the same thing inside:

- `random.sample(items, k)` (Python's standard library): partial Fisher–Yates on a copy when $$n$$ is small or $$k$$ is a large share of it. Otherwise the naive way, which needs no copy and rarely hits a duplicate.
- `np.random.default_rng().choice(n, k, replace=False)` (NumPy): also picks its method based on $$n$$ and $$k$$.
- `torch.randperm(n)[:k]` (PyTorch): shuffles all $$n$$ positions, then keeps the first $$k$$.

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
