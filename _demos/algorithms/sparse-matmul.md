---
title: Sparse matrix multiplication
date: 2026-12-20
description: Multiplying matrices that are mostly zeros. Store only the nonzeros (CSR), skip the products that can't matter, and know when it's actually faster.
---

> It is my experience that proofs involving matrices can be shortened by 50% if one throws the matrices out.
> <span class="caption">— Emil Artin</span>

## The idea

When most entries are 0, most of the work in $$C = AB$$ is multiplying zeros. So: **store only the nonzeros, and only multiply pairs that can produce something.**

## Why it matters

Lots of data in ML is naturally a huge, almost empty matrix. A social graph with 1M users is a 1M × 1M matrix: $$10^{12}$$ cells, about 4 TB as dense floats. With ~100 friends each, only $$10^8$$ cells are nonzero, about 1 GB stored sparsely. Dense isn't slow there, it's impossible.

![Four sparse matrices in ML: documents × words, a graph, ratings, one-hot categories](/assets/images/algorithms/sparse-matmul/why-sparse.svg)
<p class="caption">Coloured = nonzero. In each case, multiplying by the matrix does something meaningful, and almost all of the dense work would be multiplying zeros.</p>

## Storing it: CSR

![A 4×4 matrix and its CSR arrays](/assets/images/algorithms/sparse-matmul/csr.svg)
<p class="caption">CSR (compressed sparse row): memory goes from n·m numbers to about 2·nnz + n, where nnz = number of nonzeros.</p>

Other formats, one line each:

- **COO**: a list of (row, col, value) triples. Easiest to build, then convert.
- **CSC**: CSR but by columns. Fast column access.
- **dict of dicts** `{row: {col: value}}`: the simplest thing to write by hand in Python.

## Multiplying: think in rows

$$C_{ij} = \sum_k A_{ik} B_{kj}$$

A term is nonzero only if **both** $$A_{ik} \neq 0$$ and $$B_{kj} \neq 0$$. Reorder the loops and you get a nicer picture: **row $$i$$ of $$C$$ is a weighted sum of rows of $$B$$**, with the weights taken from row $$i$$ of $$A$$. Zeros in $$A$$ mean "skip that row of $$B$$".

![Row i of C as a weighted sum of rows of B](/assets/images/algorithms/sparse-matmul/row-combination.svg)

```python
def to_sparse(M):
    # keep only the nonzeros: {row: {col: value}}
    S = {}
    for i, row in enumerate(M):
        nz = {j: v for j, v in enumerate(row) if v != 0}
        if nz:
            S[i] = nz
    return S

def sparse_matmul(A, B):
    n, p = len(A), len(B[0])
    SA, SB = to_sparse(A), to_sparse(B)
    C = [[0] * p for _ in range(n)]
    for i, row in SA.items():                       # each nonzero row of A
        for k, a_ik in row.items():                 # each nonzero A[i][k]
            # ... meets each nonzero B[k][j] in row k of B
            for j, b_kj in SB.get(k, {}).items():
                C[i][j] += a_ik * b_kj
    return C

A = [[1, 0, 0], [-1, 0, 3]]
B = [[7, 0, 0], [0, 0, 0], [0, 0, 1]]
sparse_matmul(A, B)   # [[7, 0, 0], [-7, 0, 3]]
```

In practice you'd use a library:

```python
import scipy.sparse as sp
C = sp.csr_matrix(A) @ sp.csr_matrix(B)           # sparse @ sparse

import torch
C = torch.sparse.mm(torch.tensor(A, dtype=torch.float).to_sparse(),
                    torch.tensor(B, dtype=torch.float))   # sparse @ dense
```

**Cost.** Dense: $$n \cdot m \cdot p$$ multiplications. Sparse: one per matching pair, roughly $$n\,m\,p \cdot d_A\, d_B$$ for densities $$d_A, d_B$$. Two 1000×1000 matrices at 1% density: $$10^9$$ dense multiplications vs about $$10^5$$ useful ones.

## When it's not worth it

- **Overhead per nonzero.** Every value drags an index along, and memory access jumps around. Dense matmul on a GPU is so optimised that sparse only wins when the matrix is *very* sparse (often a few % or less). Measure.
- **The output can be much denser than the inputs** (fill-in). $$C_{ij} \neq 0$$ as soon as *one* $$k$$ links row $$i$$ of $$A$$ to column $$j$$ of $$B$$. Extreme case: one full column times one full row,

  $$\begin{bmatrix}1&0&0&0\\1&0&0&0\\1&0&0&0\\1&0&0&0\end{bmatrix}\begin{bmatrix}1&1&1&1\\0&0&0&0\\0&0&0&0\\0&0&0&0\end{bmatrix} = \begin{bmatrix}1&1&1&1\\1&1&1&1\\1&1&1&1\\1&1&1&1\end{bmatrix}$$

  4 + 4 nonzeros in, 16 out. A realistic case: squaring a graph's adjacency matrix gives friends of friends, so ~100 nonzeros per row become up to ~10,000.

### Structured sparsity: the GPU-friendly middle ground

GPUs are fast when thousands of threads do exactly the same work in lockstep. Zeros in random places break that: each row has a different amount of work, and the lookups jump around memory. So a matrix that's 50% zeros *at random* usually runs no faster on a GPU than the dense one.

**2:4 sparsity** makes the zeros predictable: in every group of 4 consecutive weights, at most 2 are nonzero.

![2:4 sparsity: keep 2 of every 4 weights, store them with small indices](/assets/images/algorithms/sparse-matmul/two-four.svg)

To get there: train the model dense, zero the 2 smallest weights in each group, then fine-tune a little to recover accuracy.

```python
w = W.view(-1, 4)                               # groups of 4 along each row
idx = w.abs().topk(2, dim=1).indices            # the 2 biggest in each group
mask = torch.zeros_like(w).scatter_(1, idx, 1.0)
W_24 = (w * mask).view_as(W)                    # exactly 2 nonzeros per group
```

The catch: it's exactly 50% sparsity, no more. Up to 2× faster applies to the matmul itself, on NVIDIA Ampere GPUs (A100) and newer. The whole model speeds up less, because not everything is a matmul.

## In one sentence

Store only the nonzeros (CSR), and build each row of $$C$$ by adding up the rows of $$B$$ picked out by the nonzeros of $$A$$.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Why loop over row k of B instead of column j of B?* CSR gives you rows for free. Doing "row of A · column of B" means checking every (i, j) pair, and most of those dot products are 0: wasted work.
- *Time complexity of the dict version?* One step per matching pair: the sum over nonzero $$A_{ik}$$ of nnz(row $$k$$ of $$B$$). Plus building the dicts, which costs a full scan if the inputs start dense.
- *What if only A is sparse and B is dense?* Same loop: for each nonzero $$A_{ik}$$, add $$A_{ik}$$ × (all of row $$k$$ of $$B$$). Cost nnz(A)·p. That's `torch.sparse.mm(sparse, dense)`, and it's GNN message passing.
- *Memory of CSR?* nnz values + nnz column indices + (n + 1) row pointers.
- *COO vs CSR vs CSC?* COO to build, CSR for fast rows (and $$Ax$$), CSC for fast columns.
- *Why is sparse hard on GPUs?* Irregular memory access, and rows with very different nonzero counts give threads very different amounts of work. Hence structured sparsity like 2:4.
- *For a 0/1 document × word matrix X, what's $$XX^\top$$?* Entry (i, j) = number of words documents i and j share. That's the numerator of [Jaccard similarity](/demos/jaccard-similarity/).

</details>