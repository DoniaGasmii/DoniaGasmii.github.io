---
title: Sparse matrix multiplication
date: 2026-12-20
description: Multiplying matrices that are mostly zeros. Store only the nonzeros (CSR), skip the products that can't matter, and know when it's actually faster.
---

## The idea

When most entries are 0, most of the work in $$C = AB$$ is multiplying zeros. So: **store only the nonzeros, and only multiply pairs that can produce something.**

This shows up all over ML: bag-of-words and TF-IDF features, one-hot categorical features, a graph's adjacency matrix (a GNN layer is basically $$\hat{A}X$$), user × item rating matrices, pruned weights.

## Storing it: CSR

![A 4×4 matrix and its CSR arrays](/assets/images/sparse-matmul/csr.svg)
<p class="caption">CSR (compressed sparse row): memory goes from n·m numbers to about 2·nnz + n, where nnz = number of nonzeros.</p>

Other formats, one line each:

- **COO**: a list of (row, col, value) triples. Easiest to build, then convert.
- **CSC**: CSR but by columns. Fast column access.
- **dict of dicts** `{row: {col: value}}`: the simplest thing to write by hand in Python.

## Multiplying: think in rows

$$C_{ij} = \sum_k A_{ik} B_{kj}$$

A term is nonzero only if **both** $$A_{ik} \neq 0$$ and $$B_{kj} \neq 0$$. Reorder the loops and you get a nicer picture: **row $$i$$ of $$C$$ is a weighted sum of rows of $$B$$**, with the weights taken from row $$i$$ of $$A$$. Zeros in $$A$$ mean "skip that row of $$B$$".

![Row i of C as a weighted sum of rows of B](/assets/images/sparse-matmul/row-combination.svg)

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
- **The output can be much denser than the inputs** (fill-in): two sparse matrices can multiply into a nearly dense one.
- **Structured sparsity** is the GPU-friendly compromise: with 2:4 sparsity (2 zeros in every block of 4 weights), NVIDIA's Ampere tensor cores skip the zeros in hardware, up to 2× faster matmul.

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
