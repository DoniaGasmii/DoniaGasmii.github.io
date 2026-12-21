---
title: Smart load balancing
date: 2026-12-20
description: Sharing work between machines. Scaling out, load balancers, routing policies, consistent hashing, failover, scheduling jobs of known size (greedy and LPT), and Meta's Rebalancer.
---

Have you ever wondered how big web apps handle millions of requests (billions, in Meta's case) without breaking a sweat? No single machine does it. The work is shared between many of them, and something has to decide **who does what**. That's load balancing.

## Scaling up or scaling out

Say your app runs on one server, and it can't keep up any more. Two ways out:

![Vertical scaling: one bigger machine. Horizontal scaling: several machines](/assets/images/algorithms/smart-load-balancing/scaling.svg)

- **Vertical scaling**: a bigger machine, with more CPU, RAM or GPUs. Nothing changes in the code, but there's a limit to how big it gets.
- **Horizontal scaling**: more machines. No such limit, but now the work has to be split between them.

How we split depends on what the machines hold:

- **Stateless servers** all run the same code and keep nothing between requests, so any of them can answer. We just **spread the requests**.
- **Data** (caches, databases) doesn't fit that: a key lives on specific machines. We **partition** it (each machine holds a part), **replicate** it (each holds a copy), or both.

## The load balancer

A **load balancer** (LB) sits in front of a group of servers and picks one for each request. Clients only know the LB's address. That gives us three things:

- **Responsiveness**: no server drowns in requests while another sits idle.
- **Availability**: the LB runs **health checks**, and a server that stops answering gets no more requests.
- **Scalability**: servers can be added or removed behind it, and clients don't notice.

It's worth understanding even if you never build one. It shapes how you **design** an app (can any server answer this request?), how you **troubleshoot** it (is one server slow, or all of them?) and what you **optimise** (more servers, or a better split?).

The same question, "which machine gets this?", comes back at every layer:

![Clients, load balancer, app servers, routing to caches, then databases](/assets/images/algorithms/smart-load-balancing/tiers.svg)
<p class="caption">Simplified: on a cache miss, it's usually the app server that queries the database. The second "route" box is often not a machine, just a few lines in the cache client.</p>

- **App servers**: stateless, so any one will do. This is the classic load balancer.
- **Caches**: the request must reach the machine that has the key, so the key decides.
- **Databases**: reads can go to any replica (which may lag a little behind), writes usually go to the primary. If the data is partitioned, the key decides again.

## How does it choose?

There are two broad families. **Static** policies follow a fixed rule and ignore how busy the servers are right now. **Dynamic** ones look at the current load before choosing.

Alice and Bob each send two requests. Same four requests, six policies:

![Six load balancing policies on the same four requests](/assets/images/algorithms/smart-load-balancing/policies.svg)

| policy | sends the request to | good when |
|---|---|---|
| **static** | | |
| Round robin | each server in turn | requests cost about the same |
| Weighted round robin | each in turn, bigger servers more often | servers have different sizes |
| Sticky round robin | each in turn for new clients, then always the same one | the server remembers the client (a session) |
| Hash | the server given by hash(client IP, URL...) | the same key should hit the same server |
| **dynamic** | | |
| Least connections | the server with the fewest open requests | some requests are much longer |
| Least time | the server with fast answers and few open requests | servers slow down unevenly |

**Static** is simple and fast, but blind: if a server slows down, it keeps getting its usual share. Weights don't fix that, because they're usually set by hand and don't change by themselves.

**Dynamic** adapts, but the LB has to track every server, and what it sees is only a clue: one heavy request and one tiny request both count as one connection.

Sticky and hash give up some balance to keep a client on the same server: if Alice is a very heavy user, her server suffers.

**Layer 4 or layer 7?** That's a separate choice: not how the LB picks, but how much of the request it can see.

- **Layer 4** (transport) sees only IP addresses and ports. Fast, and works for any protocol.
- **Layer 7** (application) reads the HTTP request: URL, headers, cookies. It can send `/images` to one group and `/api` to another, or hash on a user ID. More work per request.

## Power of two random choices

Least connections needs an up-to-date view of *every* server. With many servers and several LBs, that's costly, and stale counts are dangerous: all the LBs rush to the same "emptiest" server. The cheap fix: pick **2 random servers** and send the request to the less loaded one.

That one extra look changes a lot. Throwing $$n$$ balls into $$n$$ bins, pure random gives a fullest bin of about $$\log n / \log\log n$$; two choices gives about $$\log\log n$$. In a quick simulation with $$n = 100{,}000$$: max load 7–8 at random, 3–4 with two choices.

```python
import random

def two_choices(loads):
    a, b = random.randrange(len(loads)), random.randrange(len(loads))
    w = a if loads[a] <= loads[b] else b   # the less loaded of the two
    loads[w] += 1
    return w
```

## Consistent hashing: same key, same server

Say each app server keeps a local cache. If a user always lands on the same server, their data is already there. The simple way is `hash(user) % n`, with $$n$$ servers.

The catch is when $$n$$ changes. Going from 3 to 4 servers, a key stays put only if `hash % 3 == hash % 4`, which is true for 1 key in 4. So **75% of keys move**, and their cached data is useless.

**Consistent hashing** puts both servers and keys on a circle, at the position given by their hash. A key belongs to the first server clockwise.

![Consistent hashing ring before and after adding a server](/assets/images/algorithms/smart-load-balancing/consistent-hashing.svg)

The new server only takes keys from the arc just before it. Nobody else is affected. On average, going from $$n$$ to $$n+1$$ servers moves only $$1/(n+1)$$ of the keys: 25% here instead of 75%, and about 1% instead of 99% going from 100 to 101.

**Virtual nodes.** With one point per server, some arcs are much longer than others, and when a server dies its whole load falls on one neighbour. So each server gets many points, say 100. The arcs even out, and a dead server's keys are shared among all the others.

```python
import bisect, hashlib

def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)

class Ring:
    def __init__(self, servers, vnodes=100):
        self.points = sorted((h(f"{s}#{i}"), s)          # 100 points per server
                             for s in servers for i in range(vnodes))

    def lookup(self, key):
        i = bisect.bisect(self.points, (h(key),))        # next point clockwise
        return self.points[i % len(self.points)][1]      # wrap around at the end
```

It balances *keys*, not *load*: one very popular key still lands on a single server.

## What if the load balancer dies?

Servers can fail safely now, but every request goes through the LB. If it's alone, it's a **single point of failure**. So in practice there are at least two:

![Active–passive and active–active load balancers](/assets/images/algorithms/smart-load-balancing/failover.svg)

- **Active–passive**: LB 1 does all the work while LB 2 checks that it's alive (a *heartbeat*). If it stops, LB 2 takes over its IP address, so clients keep using the same one.
- **Active–active**: both take traffic, for example because DNS gives out both addresses. No idle machine, but if both run at 70%, the survivor would need 140%.

## In practice: don't write your own

Teams rarely build a load balancer. They pick one of these:

- **A reverse proxy** they run themselves, like **HAProxy** or **nginx**. A reverse proxy is a server that stands in front of yours and answers clients on their behalf.
- **A managed one** from their cloud provider, like AWS **Elastic Load Balancing**. It comes in layer 7 (Application Load Balancer) and layer 4 (Network Load Balancer) versions, and AWS takes care of scaling it and keeping it available.

Since all the traffic passes through it, it's also a handy place for other jobs, like **TLS termination** (often still called SSL termination): it handles the HTTPS encryption with clients, so the certificates live in one place and the servers don't have to do it.

What's left for you is choosing the policy, often in one line. In nginx:

```nginx
upstream app {
    least_conn;                    # the policy (default: round robin)
    server 10.0.0.1 weight=2;      # a bigger server
    server 10.0.0.2;
    server 10.0.0.3;
}

server {
    listen 80;
    location / {
        proxy_pass http://app;     # send requests to the group above
    }
}
```

Replace `least_conn` with `random two least_conn` for the power of two choices, or `hash $request_uri consistent` for consistent hashing.

## Microservices: one load balancer per service

A **monolith** is one big application that does everything. With **microservices**, you split it into small ones (search, cart, payment...). Each runs on its own, usually has its own database, and talks to the others over the network.

Put a load balancer in front of each service, and each one can **scale independently**:

![A gateway sends each URL to a service, and each service has its own load balancer and number of copies](/assets/images/algorithms/smart-load-balancing/microservices.svg)
<p class="caption">The gateway is a layer 7 router: it reads the URL to pick the service. Then the service's LB picks the copy. That LB is often built into the platform (a Kubernetes Service, for example), not a separate machine.</p>

If search gets busy, you add copies of search only. With a monolith, you'd have to copy the whole application. The price is more moving parts: calls that used to be inside one program now cross the network, and can be slow or fail.

## What a load balancer can't fix

Adding servers only helps if the servers are the **bottleneck**. Often it's something else:

- **The database.** Ten times more app servers can mean ten times more queries on the same database. It needs its own fixes: indexes, caching, read replicas, partitioning.
- **The algorithm.** With an $$O(n^2)$$ algorithm, 10 times more data means 100 times more work. More servers answer more requests at once, but they don't make one slow request any faster.
- **Contention.** Servers that wait for the same thing (a lock, a row everyone updates) still go one at a time. If 5% of the work can't be done in parallel, you'll never go more than 20 times faster, however many servers you add. This is **Amdahl's law**.

So first find what's saturated, then scale that.

## When you know the job sizes

So far, requests arrive one by one and we don't know how long they'll take. For batch work (training data, a queue of jobs) we often do, and we can plan.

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

## At Meta's scale: Rebalancer

Real assignments have more rules than "finish early": a server has limited CPU *and* memory, two copies of the same data shouldn't share a rack, and moving things around has a cost. LPT can't express that.

[Rebalancer](https://engineering.fb.com/2026/09/21/open-source/rebalancer-generic-high-performance-library-assignment-problems/) is the library Meta built for this, open-sourced in September 2026. You describe the problem, it finds the assignment:

- **Objects** go into **bins**: tasks into servers, servers into services, even meetings into rooms.
- **Constraints** must hold: "no server above its CPU limit".
- **Objectives** should be as good as possible: "keep the servers evenly loaded".

It doesn't route each request as it arrives, like a load balancer. It takes the whole picture and decides **what lives where**.

It has two ways to solve:

- **Exact**: turn it into a mixed-integer program (MIP) and give it to a standard solver. Optimal, but too slow for the largest problems.
- **Local search**: start from an assignment, try many small changes, apply the best one, repeat until nothing helps. No promise of the optimum, but it scales, and it's what Meta uses for almost all its large problems.

Local search on our 8 jobs, starting from greedy's result:

![One swap takes the greedy schedule from 13 to 11](/assets/images/algorithms/smart-load-balancing/local-search.svg)

One swap and we reach the optimum. Here is a toy version (mine, not Rebalancer's code):

```python
def local_search(bins):
    bins = [list(b) for b in bins]
    while True:
        load = [sum(b) for b in bins]
        hot = load.index(max(load))              # the busiest worker
        best, change = load[hot], None
        for w in range(len(bins)):
            if w == hot:
                continue
            for a in bins[hot]:
                for b in bins[w] + [0]:          # swap a and b (0: just move a)
                    worst = max(load[hot] - a + b, load[w] + a - b)
                    if worst < best:
                        best, change = worst, (w, a, b)
        if change is None:                       # nothing helps: stop
            return max(load), bins
        w, a, b = change
        bins[hot].remove(a); bins[w].append(a)
        if b:
            bins[w].remove(b); bins[hot].append(b)

local_search([[6, 3], [8, 2], [1, 4, 3, 5]])
# (11, [[6, 5], [8, 2], [1, 4, 3, 3]])
```

**The swaps matter.** If we could only *move* jobs, we'd move the 1 to another worker, reach 12, and get stuck: no single move improves on that. This is a **local optimum**, and the choice of allowed changes decides how easily you fall into one.

**At scale**, Meta reports about 40 million problems solved per day. With 265,000 objects and 3,200 bins, 99% of runs finish within 12 seconds.

## Where it shows up in ML

- **Data-parallel training**: each step waits for the slowest GPU. Batches with very different sequence lengths give very different amounts of work, so people bucket or pack sequences by length.
- **Mixture of Experts**: the router has to spread tokens evenly over experts. See [load balancing in MoEs](/demos/load-balancing/).
- **Serving**: routing requests to model replicas, where each request's length (and cost) isn't known in advance. Sending requests that start with the same prompt to the same replica lets it reuse its [KV cache](/demos/attention/): the local cache idea again.

## In short

- Requests of unknown size: spread them with round robin, least connections or two random choices.
- Data or a local cache behind it: let the key decide, with consistent hashing.
- Jobs of known size: sort big to small and feed the least-loaded worker.
- Jobs with many rules: describe objects, bins and constraints, and let a solver search.
- Never run just one load balancer.
- And before adding servers, check that the servers are the bottleneck.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Layer 4 or layer 7 to route by URL?* Layer 7. Layer 4 never looks inside the request.
- *Why not `hash(key) % n`?* When n changes, almost every key changes server. With consistent hashing, only about 1/n of them do.
- *Why virtual nodes?* More even arcs, and a dead server's keys are shared among all the others instead of falling on one neighbour.
- *Active–active at 70% each: what's wrong?* If one dies, the other can't take 140%.
- *Sticky round robin or hash: what's the difference?* Both keep a client on one server. Sticky has to remember who went where; hash recomputes it, so there's nothing to store.
- *Why can least time backfire?* A server that fails instantly looks very fast, and attracts everyone. Count errors too.
- *Load balancer or Rebalancer?* One picks a server for each request, right now. The other plans the placement of everything, from the whole picture.
- *Why does local search get stuck?* It only accepts improvements, so it stops when no small change helps, even if a better solution is two changes away.
- *What is TLS termination?* The load balancer decrypts HTTPS, so the servers behind it don't have to. A layer 7 balancer needs this to read an HTTPS request at all.
- *You double the servers and nothing gets faster. Why?* The bottleneck is elsewhere: the database, a lock, or a single request that's slow by itself.
- *Where does 20 times come from in Amdahl's law?* With infinitely many servers, the parallel 95% takes no time, but the other 5% is still there: 1 / 0.05 = 20.
- *Why is the optimum at least max(total / k, biggest job)?* Some worker gets at least the average, and the worker holding the biggest job takes at least that long.
- *Why does sorting first help?* Late big jobs are what hurt greedy. Placing them first leaves only small jobs at the end, and those can't overshoot by much.
- *Heap or just scan for the minimum?* A scan is $$O(k)$$ per job, so $$O(nk)$$ total. A heap is $$O(\log k)$$ per job. For small $$k$$ either is fine.
- *A case where greedy in arrival order does badly?* Lots of small jobs first, then one huge job: it lands on a worker that's already busy.
- *Why does a second random choice help so much, and does a third?* The second look almost always avoids the overloaded bins. Going from 2 to $$d$$ choices only improves $$\log\log n / \log 2$$ to $$\log\log n / \log d$$, a constant factor.
- *Workers with different speeds?* Give each job to the worker that would *finish* it first: smallest (load + job) / speed.
- *Why does balance matter so much in synchronous training?* All GPUs wait at the gradient all-reduce, so step time = slowest GPU. One overloaded GPU idles all the others.

</details>

## Sources

- [What is load balancing?](https://www.ibm.com/think/topics/load-balancing), IBM
- [Rebalancer](https://engineering.fb.com/2026/09/21/open-source/rebalancer-generic-high-performance-library-assignment-problems/), Engineering at Meta, and its [OSDI 2024 paper](https://www.usenix.org/conference/osdi24/presentation/kumar)
