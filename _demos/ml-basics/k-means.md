---
title: K-means clustering
date: 2026-12-21
description: Assign each point to its nearest centre, move the centres, repeat. From scratch in NumPy, k-means++, how to pick k, and when it fails.
---

## The idea

You have points without labels and want to split them into $$k$$ groups. K-means repeats two steps:

1. **Assign**: each point joins its nearest centroid.
2. **Update**: each centroid moves to the mean of its points.

Stop when nothing moves.

![K-means on 24 points: random start, assign, update, converged](/assets/images/ml-basics/k-means/steps.svg)
<p class="caption">k = 3. Big circles are centroids, dots are data points. The start is bad on purpose (two centroids in the same group), and it still recovers here.</p>

**See it move:** [Naftali Harris's visualisation](https://www.naftaliharris.com/blog/visualizing-k-means-clustering/) lets you place the centroids yourself and click through assign / update. Try the smiley dataset to watch it fail.

## What it minimises

The total squared distance from each point to its centroid, called the **inertia**:

$$J = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i} \rVert^2$$

where $$c_i$$ is the cluster of point $$i$$ and $$\mu_j$$ is the centroid of cluster $$j$$. Neither step can increase $$J$$: the nearest centroid is the best choice for a point, and the mean is the best centre for a group. So it always converges, but maybe to a **local** minimum that depends on the start.

## From scratch

```python
import numpy as np

def kmeans(X, k, n_iters=100, seed=0):
    rng = np.random.default_rng(seed)
    # start from k different data points
    centroids = X[rng.choice(len(X), k, replace=False)].astype(float)

    for _ in range(n_iters):
        # 1. assign: squared distance from every point to every centroid
        diff = X[:, None, :] - centroids[None, :, :]     # (n, k, d)
        labels = (diff ** 2).sum(axis=2).argmin(axis=1)  # (n,)

        # 2. update: mean of each cluster (an empty one stays where it is)
        new = centroids.copy()
        for j in range(k):
            if (labels == j).any():
                new[j] = X[labels == j].mean(axis=0)

        if np.allclose(new, centroids):                  # nothing moved: done
            break
        centroids = new

    return labels, centroids

X = np.array([[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8]])
labels, centroids = kmeans(X, k=2)
# points 0-2 share one label, 3-5 the other
# centroids: (1.33, 1.33) and (8.33, 8.33)
```

**The line to understand:** `X[:, None, :] - centroids[None, :, :]` broadcasts (n, 1, d) against (1, k, d), so you get every point minus every centroid with no loop.

**Cost:** $$O(n \cdot k \cdot d)$$ per iteration.

## With a library

```python
from sklearn.cluster import KMeans

km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
km.labels_, km.cluster_centers_, km.inertia_
km.predict([[0, 0]])     # cluster of a new point
```

`n_init=10` runs it from 10 different starts and keeps the lowest inertia.

## A better start: k-means++

Random starts can put two centroids in the same group. **K-means++** spreads them out: pick the first at random, then pick each next one with probability proportional to its squared distance to the nearest centroid chosen so far. It's scikit-learn's default.

```python
def kmeans_pp_init(X, k, rng):
    centroids = [X[rng.integers(len(X))]]
    while len(centroids) < k:
        diff = X[:, None, :] - np.array(centroids)[None, :, :]
        d2 = (diff ** 2).sum(axis=2).min(axis=1)   # distance² to the nearest one
        centroids.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centroids, dtype=float)
```

## Choosing k

- **Elbow**: plot inertia against $$k$$ and look for where it stops dropping fast. Don't just take the lowest: inertia keeps going down as $$k$$ grows, and hits 0 when every point is its own cluster.
- **Silhouette score**: compares the distance to your own cluster with the distance to the next nearest one. From -1 to 1, higher is better.

## When it fails

- **Non-round clusters** (rings, moons) or very different sizes. Try DBSCAN or a Gaussian mixture.
- **Features on different scales**: salary in euros drowns age in years. Standardise first.
- **Outliers**: a mean gets dragged by one far point. K-medoids is more robust.

## In one sentence

Assign points to the nearest centroid, move each centroid to the mean of its points, repeat until nothing moves, and run it from several starts.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Does it always converge?* Yes. The inertia never goes up and there are finitely many ways to assign the points. But only to a local minimum.
- *What if a cluster becomes empty?* Keep the old centroid (as above), or move it to a point far from its centroid.
- *Why the mean?* It's the point that minimises the sum of squared distances. For absolute (L1) distances it would be the median: k-medians.
- *Why skip the square root?* It doesn't change which centroid is nearest, so it's wasted work.
- *The (n, k, d) array doesn't fit in memory?* Use $$\lVert x - \mu \rVert^2 = \lVert x \rVert^2 - 2\,x \cdot \mu + \lVert \mu \rVert^2$$, which only needs an (n, k) matrix. Or use mini-batch k-means.
- *K-means vs KNN?* K-means is unsupervised clustering, k = number of clusters. KNN is supervised prediction, k = number of neighbours that vote.
- *Link with Gaussian mixtures?* K-means is the hard-assignment version of EM, with round clusters of equal size.

</details>
