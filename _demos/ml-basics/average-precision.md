---
title: Average precision
date: 2026-12-21
description: One number for how well a binary classifier ranks positives above negatives. Worked example, from scratch, and why it beats accuracy on rare classes.
---

## The idea

A classifier gives each example a score. Sort by score, highest first. **Average precision (AP)** asks one question: *are the positives at the top?*

**Recipe:** walk down the ranking. Each time you hit a positive, write down the precision so far. AP is the average of those numbers.

- **Precision**: of the examples I flagged, how many are really positive? $$TP / (TP + FP)$$
- **Recall**: of all the real positives, how many did I flag? $$TP / (TP + FN)$$

![A ranking of 6 examples and its precision-recall curve](/assets/images/ml-basics/average-precision/ranking.svg)
<p class="caption">3 positives, found at ranks 1, 3 and 4. AP is the shaded area: each positive adds a bar of width 1/3.</p>

$$\text{AP} = \frac{1}{3}\left(\frac{1}{1} + \frac{2}{3} + \frac{3}{4}\right) \approx 0.81$$

- **A negative high up hurts.** Rank 2 lowers the precision of every positive below it.
- **Negatives at the bottom are free.** Ranks 5 and 6 don't change AP.

## Why the curve matters: picking a threshold

To turn scores into yes/no, pick a threshold: everything at or above it is called positive. Each point on the curve is one threshold, and moving it is a trade-off:

| Threshold | Called positive | Precision | Recall | The cost |
|---|---|---|---|---|
| 0.9 | rank 1 | 1 | 1/3 | misses ranks 3 and 4 (false negatives) |
| 0.6 | ranks 1–4 | 3/4 | 1 | rank 2 is a false alarm (false positive) |

Lower the threshold and recall goes up, but precision usually goes down. AP sums up the whole curve in one number, so it judges the ranking itself without choosing a threshold.

In general, with $$P_n$$ and $$R_n$$ the precision and recall at the $$n$$-th threshold:

$$\text{AP} = \sum_n (R_n - R_{n-1})\, P_n$$

This is the same recipe: recall only goes up when you hit a positive, by 1 / (number of positives), so only the positives count, each with weight 1/3 here.

## From scratch

```python
def average_precision(y_true, scores):
    # sort the labels by score, highest first
    ranked = [y for _, y in sorted(zip(scores, y_true), key=lambda p: -p[0])]
    hits, total = 0, 0.0
    for rank, y in enumerate(ranked, start=1):
        if y == 1:
            hits += 1
            total += hits / rank          # precision at this positive
    return total / hits if hits else 0.0

y_true = [1, 0, 1, 1, 0, 0]
scores = [0.9, 0.8, 0.7, 0.6, 0.4, 0.2]
average_precision(y_true, scores)         # 0.8056
```

**Cost:** $$O(n \log n)$$, all of it from the sort.

**In NumPy, and safe with ties.** If two examples have the same score, no threshold can separate them, so they must be counted together. The loop above depends on their order; this version doesn't:

```python
import numpy as np

def average_precision_np(y_true, scores):
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    order = np.argsort(-scores)
    y, s = y_true[order], scores[order]
    last = np.append(s[1:] != s[:-1], True)     # last item of each group of ties
    tp = np.cumsum(y)[last]
    n_flagged = np.arange(1, len(y) + 1)[last]
    if tp[-1] == 0:
        return 0.0                              # no positives
    precision, recall = tp / n_flagged, tp / tp[-1]
    return float(np.sum(np.diff(recall, prepend=0) * precision))
```

## With a library

```python
from sklearn.metrics import average_precision_score

average_precision_score(y_true, scores)   # 0.8056
```

Pass it **scores or probabilities, not 0/1 predictions**. With hard predictions there's no ranking left to judge.

## How to read it

- **1.0** = every positive is ranked above every negative.
- **Random scores** give about the **fraction of positives**. So 0.30 is terrible on balanced data and excellent when 1% are positive. Always compare to that baseline.

**Why not accuracy?** With 1% fraud, always saying "not fraud" is 99% accurate and catches nothing.

**Why not ROC-AUC?** ROC uses the false positive *rate*, which stays small when there are lots of negatives. Say you have 100 positives and 10,000 negatives, and you flag 80 of the positives plus 500 negatives. The false positive rate is only 5%, which looks great, but the precision is 80/580 ≈ 14%: most alarms are false. AP sees that.

**See it move:** [MLU-Explain on precision and recall](https://mlu-explain.github.io/precision-recall/) lets you drag the threshold and watch both change.

## In one sentence

Sort by score, take the precision at each positive, average them, and compare the result to the fraction of positives.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *AP vs F1?* F1 judges one threshold. AP summarises all of them.
- *AP vs the area under the PR curve?* AP is one way to compute it, with steps. Joining the points with straight lines (the trapezoid rule) is too optimistic for PR curves.
- *AP vs mAP?* mAP is the mean of AP over several classes (object detection) or queries (search).
- *AP in object detection?* Same recipe, but a prediction counts as a true positive if its [IoU](/demos/jaccard-similarity/) with an unmatched ground-truth box is above a threshold. Divide by **all** ground-truth boxes, including the ones never detected.
- *Do the score values matter?* Only their order. Doubling every score changes nothing, so AP says nothing about calibration.
- *Why is the PR curve zigzag?* Recall never goes down as you lower the threshold, but precision drops at each negative and rises at each positive.
- *Which threshold should I deploy?* AP won't tell you. Pick a point on the PR curve from the relative cost of false alarms and misses.

</details>
