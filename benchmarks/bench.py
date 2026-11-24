"""rheapdict vs heapdict vs pqdict vs fastheapdict.

Workloads:
  push_pop   insert n random float priorities, then pop all
  decrease   insert n, then 2n random priority updates (decrease/increase-key), pop all
  dijkstra   Dijkstra on a random sparse graph (n nodes, 8 edges/node)

Usage: python benchmarks/bench.py
"""

from __future__ import annotations

import random
import time

from rheapdict import HeapDict

IMPLS = {"rheapdict": HeapDict}
try:
    from heapdict import heapdict

    IMPLS["heapdict"] = heapdict
except ImportError:
    pass
try:
    from pqdict import pqdict

    IMPLS["pqdict"] = pqdict
except ImportError:
    pass

SIZES = [10_000, 100_000, 1_000_000]


def push_pop(cls, keys, prios):
    hd = cls()
    t = time.perf_counter()
    for k, p in zip(keys, prios):
        hd[k] = p
    while hd:
        hd.popitem()
    return time.perf_counter() - t


def decrease(cls, keys, prios, updates):
    hd = cls()
    t = time.perf_counter()
    for k, p in zip(keys, prios):
        hd[k] = p
    for k, p in updates:
        hd[k] = p
    while hd:
        hd.popitem()
    return time.perf_counter() - t


def dijkstra(cls, adj):
    t = time.perf_counter()
    dist = {}
    pq = cls()
    pq[0] = 0.0
    inf = float("inf")
    while pq:
        u, du = pq.popitem()
        dist[u] = du
        for v, w in adj[u]:
            if v not in dist:
                nd = du + w
                if nd < pq.get(v, inf):
                    pq[v] = nd
    return time.perf_counter() - t


def main() -> None:
    rng = random.Random(0)
    names = list(IMPLS)
    print(f"{'workload':>10} {'n':>10} | " + " | ".join(f"{n:>10}" for n in names))
    for n in SIZES:
        keys = [f"k{i}" for i in range(n)]
        prios = [rng.random() for _ in range(n)]
        updates = [(keys[rng.randrange(n)], rng.random()) for _ in range(2 * n)]
        adj = [[(rng.randrange(n), rng.random()) for _ in range(8)] for _ in range(n)]
        for wl, fn, args in [
            ("push_pop", push_pop, (keys, prios)),
            ("decrease", decrease, (keys, prios, updates)),
            ("dijkstra", dijkstra, (adj,)),
        ]:
            ts = [fn(IMPLS[name], *args) for name in names]
            print(f"{wl:>10} {n:>10,} | " + " | ".join(f"{t:>9.3f}s" for t in ts))


if __name__ == "__main__":
    main()
