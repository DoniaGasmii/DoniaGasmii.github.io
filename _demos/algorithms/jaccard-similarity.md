---
title: Jaccard similarity
date: 2026-12-20
description: Overlap divided by union. For sets, binary vectors and boxes (IoU), for all pairs at once with one matmul, and estimated at web scale with MinHash.
---

## The idea

How similar are two sets? Count what they share, divided by everything either of them has.

![Venn diagram of two sentences' words](/assets/images/algorithms/jaccard-similarity/venn.svg)

$$J(A, B) = \frac{\lvert A \cap B\rvert }{\lvert A \cup B\rvert }$$

0 means nothing shared, 1 means identical. Dividing by the union matters: two long documents share lots of words just by being long. $$1 - J$$ is a proper distance (it satisfies the triangle inequality).

```python
def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0          # convention: two empty sets are identical
    return len(a & b) / len(a | b)

a = "the cat sat on the mat".split()
b = "the cat sat on a hat".split()
jaccard(a, b)   # 4/7 ≈ 0.57
```

## As 0/1 vectors

Write each set as a 0/1 vector over the vocabulary. Then $$J$$ = (positions where both are 1) / (positions where at least one is 1). **Shared zeros are ignored**, and that's what makes it good for sparse data: two documents both *not* containing "zebra" says nothing about them.

For counts or TF-IDF weights, the weighted version is $$\sum_i \min(x_i, y_i) \,/\, \sum_i \max(x_i, y_i)$$.

**All pairs at once.** For a 0/1 matrix $$X$$ (one row per item), $$XX^\top$$ counts the shared 1s for every pair, and $$\lvert A \cup B\rvert  = \lvert A\rvert  + \lvert B\rvert  - \lvert A \cap B\rvert $$:

```python
import torch

def pairwise_jaccard(X):
    X = X.float()                                  # (n, d), entries 0/1
    inter = X @ X.T                                # |A ∩ B| for every pair
    size = X.sum(1)
    union = size[:, None] + size[None, :] - inter  # |A| + |B| - |A ∩ B|
    return inter / union.clamp(min=1)              # avoid 0/0

X = torch.tensor([[1, 1, 0, 1],
                  [1, 0, 0, 1],
                  [0, 0, 1, 0]])
pairwise_jaccard(X)   # [[1, .67, 0], [.67, 1, 0], [0, 0, 1]]
```

With real data, $$X$$ is huge and sparse, so that matmul is a [sparse matrix multiplication](/demos/sparse-matmul/).

## IoU is Jaccard

In object detection and segmentation, **IoU** (intersection over union) is just Jaccard on sets of pixels. It's used to match predictions to ground truth (a hit when IoU ≥ 0.5), in non-max suppression, in mAP, and as a loss ($$1 - \text{IoU}$$).

```python
def box_iou(a, b):                       # boxes as (x1, y1, x2, y2)
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))     # overlap width
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))     # overlap height
    inter = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union

box_iou((0, 0, 2, 2), (1, 1, 3, 3))      # 1/7
```

## At scale: MinHash

With a billion documents you can't compare every pair, or even keep every set around. **MinHash** squeezes each set into a short signature whose matches estimate $$J$$.

![MinHash: the first element of the union decides](/assets/images/algorithms/jaccard-similarity/minhash.svg)

With $$m$$ hash functions (each one acts like a random shuffle), the estimate is the fraction of the $$m$$ minimums that match, with standard error $$\sqrt{J(1-J)/m}$$. For $$m = 128$$ and $$J = 1/3$$ that's about ±0.04, which is what simulation gives.

```python
import hashlib, random

# a well-mixed 64-bit hash (Python's hash() of an int is just the int)
def stable_hash(x):
    digest = hashlib.blake2b(str(x).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")

def minhash_signature(s, m=128, seed=0):
    rng = random.Random(seed)    # same seed → same hashes for every set
    p = (1 << 61) - 1                     # a large prime
    params = [(rng.randrange(1, p), rng.randrange(p)) for _ in range(m)]
    hs = [stable_hash(x) for x in s]
    # hash (a, b) maps h → (a·h + b) mod p; keep its minimum over the set
    return [min((a * h + b) % p for h in hs) for a, b in params]

def estimate_jaccard(sig_a, sig_b):
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)
```

To find near-duplicates without comparing all pairs, **LSH** cuts each signature into $$b$$ bands of $$r$$ values and only compares documents that match exactly on at least one band. Two documents become candidates with probability $$1 - (1 - J^r)^b$$, an S-curve that sharply separates similar pairs from dissimilar ones. This is how near-duplicate web pages are removed from LLM pretraining data (GPT-3's data pipeline used MinHash LSH).

## In one sentence

Jaccard is shared / total, it ignores shared absences, IoU is the same thing for pixels, and MinHash estimates it from short signatures when there's too much data to compare directly.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Why does P(min-hashes match) = J?* Under a random shuffle, every element of $$A \cup B$$ is equally likely to come first, and the two minimums match exactly when that first element is in $$A \cap B$$.
- *Jaccard vs cosine on 0/1 vectors?* Cosine is $$\lvert A \cap B\rvert  / \sqrt{\lvert A\rvert \lvert B\rvert }$$, Jaccard is $$\lvert A \cap B\rvert  / \lvert A \cup B\rvert $$. Jaccard is never larger, and it punishes size differences more.
- *Overlap coefficient?* $$\lvert A \cap B\rvert  / \min(\lvert A\rvert , \lvert B\rvert )$$. It's 1 whenever one set contains the other. Useful for "is this a subset?", bad for "are these the same?".
- *How many hashes for ±0.01?* The error is at most $$0.5 / \sqrt{m}$$, so $$m \approx 2500$$.
- *Text: why shingles instead of words?* A set of words ignores order ("dog bites man" = "man bites dog"). Character or word n-grams (shingles) keep some of it.
- *Why is $$1 - \text{IoU}$$ a weak loss for boxes that don't overlap?* IoU is 0 no matter how far apart they are, so there's no gradient telling the box which way to move. GIoU adds a term that does.
- *Jaccard of all pairs among n items, cost?* $$O(n^2)$$ pairs. MinHash + LSH only checks the candidate pairs.

</details>
