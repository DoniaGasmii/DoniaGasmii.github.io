---
title: Memory-efficient vectors
date: 2026-12-21
description: Don't store what you don't need. Sparse vectors and their dot product, run-length encoding, bits, smaller dtypes and product quantization.
---

## The idea

A vector of a million float32s takes 4 MB. Often most of that is waste. What to do depends on what's in it:

| the vector is... | store | example |
| --- | --- | --- |
| mostly zeros | only the nonzeros: (index, value) | word counts, one-hot |
| long runs of the same value | (value, run length) | masks, sensor logs |
| only 0s and 1s | 1 bit each | sets, flags |
| dense, all different | fewer bits per number | embeddings |

![Sparse and run-length encodings of two vectors](/assets/images/algorithms/memory-efficient-vectors/encodings.svg)

In an interview, **ask which case you're in first**. The usual answer is the first one.

## Mostly zeros: sparse vectors

Keep two arrays: the sorted **indices** of the nonzeros, and their **values**. A million dimensions with 1,000 nonzeros: 1,000 × (4 + 4) bytes = **8 KB instead of 4 MB**.

**When is it worth it?** With 4-byte indices and 4-byte values, each nonzero costs twice as much as a dense entry. So sparse only saves memory below **50% nonzeros**.

The classic follow-up is the **dot product**. Only indices present in *both* vectors matter, so walk through the two sorted lists with two pointers:

```python
class SparseVector:
    def __init__(self, dense):
        self.n = len(dense)
        self.idx = [i for i, v in enumerate(dense) if v != 0]   # sorted
        self.val = [v for v in dense if v != 0]

    def dot(self, other):
        i = j = total = 0
        while i < len(self.idx) and j < len(other.idx):
            if self.idx[i] == other.idx[j]:            # both nonzero
                total += self.val[i] * other.val[j]
                i += 1
                j += 1
            elif self.idx[i] < other.idx[j]:           # move the one behind
                i += 1
            else:
                j += 1
        return total

    def to_dense(self):
        out = [0] * self.n
        for i, v in zip(self.idx, self.val):
            out[i] = v
        return out

a = SparseVector([0, 0, 5, 0, 0, 3, 0, 0])
b = SparseVector([1, 0, 2, 0, 0, 0, 0, 4])
a.dot(b)     # 5 × 2 = 10
```

**Cost:** $$O(\text{nnz}_a + \text{nnz}_b)$$ time instead of $$O(n)$$, and $$O(\text{nnz})$$ memory, where nnz = number of nonzeros.

**The dict version** is shorter and gives fast access to any index, but Python dicts use a lot more memory per entry:

```python
def sparse_dot(a, b):                  # a, b: {index: value}
    if len(a) > len(b):
        a, b = b, a                    # loop over the smaller one
    return sum(v * b[i] for i, v in a.items() if i in b)

sparse_dot({2: 5, 5: 3}, {0: 1, 2: 2, 7: 4})   # 10
```

Many sparse vectors stacked together make a CSR matrix: see [sparse matrix multiplication](/demos/sparse-matmul/).

## Long runs: run-length encoding

```python
def rle(x):
    runs = []                          # [value, count]
    for v in x:
        if runs and runs[-1][0] == v:
            runs[-1][1] += 1
        else:
            runs.append([v, 1])
    return runs

rle([7, 7, 7, 7, 0, 0, 2, 2])          # [[7, 4], [0, 2], [2, 2]]
```

It only helps if the runs are long. On values that keep changing, it doubles the storage.

## Dense vectors: fewer bits per number

If nothing repeats, you have to give up some precision. For a 768-dimensional embedding:

| format | bytes | smaller by |
| --- | --- | --- |
| float32 | 3072 | 1× |
| float16 | 1536 | 2× |
| int8 ([quantization](/demos/quantization/)) | 768 | 4× |
| product quantization, 96 pieces | 96 | 32× |
| 1 bit (keep only the sign) | 96 | 32× |

**Product quantization (PQ)** cuts the vector into pieces (here 96 pieces of 8 numbers), runs [k-means](/demos/k-means/) with 256 centroids on each piece, and stores only the id of the nearest centroid: 1 byte per piece. The centroids are shared by all the vectors. This is how vector search libraries like FAISS fit a billion embeddings in memory.

## With a library

```python
import numpy as np
import scipy.sparse as sp

x = np.array([0, 0, 5, 0, 0, 3, 0, 0], dtype=np.float32)

s = sp.csr_matrix(x)                   # sparse: a 1 × 8 matrix
s.indices, s.data                      # [2, 5], [5., 3.]
(s @ s.T)[0, 0]                        # dot product: 34.0

np.packbits(x != 0)                    # 8 flags in 1 byte
x.astype(np.float16).nbytes            # 16 instead of 32
```

**Free win in Python:** a list of floats costs about 32 bytes per number (an 8-byte pointer plus a 24-byte object). A NumPy float32 array costs 4.

## In one sentence

Store the nonzeros if it's sparse, the runs if it repeats, the bits if it's binary, and fewer bits per number if it's dense.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *One vector has far fewer nonzeros than the other?* Loop over the short one and binary search in the long one: $$O(\text{nnz}_{\text{small}} \cdot \log \text{nnz}_{\text{big}})$$. Or use the dict version.
- *How do you read x[i] in a sparse vector?* Binary search in the sorted indices, $$O(\log \text{nnz})$$. With a dict, $$O(1)$$ on average.
- *What's the downside of sparse?* Inserting a new nonzero in sorted arrays is $$O(\text{nnz})$$, and memory access is irregular. Build with a dict, then convert.
- *Can you shrink the indices?* Yes: store the gaps between sorted indices instead of the indices. Gaps are small numbers, so they fit in fewer bits (delta encoding, used in search engines).
- *Dot product of two run-length vectors?* Two pointers over the runs: add value × value × (overlap length), then move past whichever run ends first.
- *Which of these are lossless?* Sparse, run-length and bits for 0/1 data. float16, int8, PQ and sign bits all lose precision.
- *Only need to know whether an item is in a set?* A Bloom filter: about 10 bits per item for 1% false positives, and never a false negative.

</details>
