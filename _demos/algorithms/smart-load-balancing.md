---
title: Smart load balancing
date: 2026-12-20
description: Spreading jobs over workers so nobody finishes last by a mile. Least-loaded with a heap, largest-first (LPT), and the power of two random choices.
---

## The problem

You have $$n$$ jobs with known durations and $$k$$ identical workers (GPUs, servers, threads). Each job goes to one worker. Everyone waits for the slowest worker, so the goal is to **minimise the finish time of the busiest worker** (the *makespan*).

Two easy lower bounds: no schedule beats the perfect split, total / $$k$$, or the biggest single job. Finding the exact optimum is NP-hard (for $$k = 2$$ it's the partition problem), so we use fast greedy rules that are provably close.

![Round robin vs greedy vs largest-first on the same 8 jobs](/assets/images/algorithms/smart-load-balancing/strategies.svg)
<p class="caption">Same 8 jobs, 3 workers, three rules. Round robin ignores sizes. Greedy is better, but the 5 arrives last, when every worker already has 8–10, so someone ends at 13. Largest-first hits 11, the best possible.</p>

## Rule 1: give each job to the least-loaded worker

Keep the workers in a **min-heap** keyed by load: pop the lightest, give it the job, push it back. $$O(n \log k)$$.

It's never worse than $$(2 - \tfrac{1}{k})$$ × optimal. Its weak spot: a big job arriving at the end gets stacked on top of an already busy worker.

## Rule 2: largest first (LPT)

**Sort the jobs big → small, then apply rule 1.** The big jobs get placed while there's still room, and the small ones fill in the gaps at the end. Guarantee: at most $$(\tfrac43 - \tfrac{1}{3k})$$ × optimal. $$O(n \log n)$$.

```python
import heapq

def lpt(jobs, k):
    heap = [(0, w) for w in range(k)]      # (load, worker), lightest on top
    assignment = {w: [] for w in range(k)}
    for job in sorted(jobs, reverse=True): # biggest first
        load, w = heapq.heappop(heap)      # least-loaded worker, O(log k)
        assignment[w].append(job)
        heapq.heappush(heap, (load + job, w))
    makespan = max(load for load, _ in heap)
    return makespan, assignment

lpt([6, 8, 1, 4, 3, 3, 2, 5], k=3)
# (11, {0: [8, 3], 1: [6, 3, 2], 2: [5, 4, 1]})
```

## When you don't know the sizes: power of two choices

Requests stream in (a web service, model serving) and you can't check every server's load each time. Options:

- **Round robin**: fine when requests are all alike.
- **Least-loaded**: great, but needs a fresh view of *every* worker's load, which is costly at scale.
- **Power of two choices**: pick **2 random workers** and send the job to the less loaded one.

That one extra look changes a lot. Throwing $$n$$ balls into $$n$$ bins, pure random gives a fullest bin of about $$\log n / \log\log n$$; two choices gives about $$\log\log n$$. In a quick simulation with $$n = 100{,}000$$: max load 7–8 at random, 3–4 with two choices.

```python
import random

def two_choices(loads):
    a, b = random.randrange(len(loads)), random.randrange(len(loads))
    w = a if loads[a] <= loads[b] else b   # the less loaded of the two
    loads[w] += 1
    return w
```

## Where it shows up in ML

- **Data-parallel training**: each step waits for the slowest GPU. Batches with very different sequence lengths give very different amounts of work, so people bucket or pack sequences by length.
- **Mixture of Experts**: the router has to spread tokens evenly over experts. See [load balancing in MoEs](/demos/load-balancing/).
- **Serving**: routing requests to model replicas, where each request's length (and cost) isn't known in advance.

## In one sentence

Sort big to small and always feed the least-loaded worker (with a heap); when you can't see every worker's load, checking just two random ones is almost as good.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Why is the optimum at least max(total / k, biggest job)?* Some worker gets at least the average, and the worker holding the biggest job takes at least that long.
- *Why does sorting first help?* Late big jobs are what hurt greedy. Placing them first leaves only small jobs at the end, and those can't overshoot by much.
- *Heap or just scan for the minimum?* A scan is $$O(k)$$ per job, so $$O(nk)$$ total. A heap is $$O(\log k)$$ per job. For small $$k$$ either is fine.
- *A case where greedy in arrival order does badly?* Lots of small jobs first, then one huge job: it lands on a worker that's already busy.
- *Why does a second random choice help so much, and does a third?* The second look almost always avoids the overloaded bins. Going from 2 to $$d$$ choices only improves $$\log\log n / \log 2$$ to $$\log\log n / \log d$$, a constant factor.
- *Workers with different speeds?* Give each job to the worker that would *finish* it first: smallest (load + job) / speed.
- *Why does balance matter so much in synchronous training?* All GPUs wait at the gradient all-reduce, so step time = slowest GPU. One overloaded GPU idles all the others.

</details>
