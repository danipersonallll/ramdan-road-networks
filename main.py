#!/usr/bin/env python3
"""Multi-source Dijkstra for up to 32 road networks (N<=5000, M<=25000).

Flat adjacency built by counting sort, heap entries packed into one
integer (distance << 13 | node), stale entries skipped by distance
check. Reads /input/<id>.in, writes /output/<id>.out.
Zero-length roads and unreachable nodes are handled exactly.
"""
import os
from heapq import heappush, heappop

def solve(data):
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it); m = next(it); s = next(it)
        hubs = [next(it) for _ in range(s)]
        deg = [0] * n
        edges = []
        for _ in range(m):
            u = next(it); v = next(it); w = next(it)
            edges.append((u, v, w)); deg[u] += 1
        start = [0] * (n + 1)
        for i in range(n):
            start[i + 1] = start[i] + deg[i]
        adj_v = [0] * m; adj_w = [0] * m
        cur = start[:-1][:]
        for u, v, w in edges:
            j = cur[u]; adj_v[j] = v; adj_w[j] = w; cur[u] = j + 1
        INF = 1 << 62
        dist = [INF] * n
        heap = []
        for h in hubs:
            if dist[h] > 0:
                dist[h] = 0; heappush(heap, h)
        push = heappush; pop = heappop
        while heap:
            packed = pop(heap)
            d = packed >> 13; u = packed & 8191
            if d != dist[u]:
                continue
            # Local bindings only: the inner edge loop is the hot path
            # on the 32-network tests, attribute/global lookups add up.
            for j in range(start[u], start[u + 1]):
                v = adj_v[j]; nd = d + adj_w[j]
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd << 13) | v)
        cnt = 0; total = 0
        for d in dist:
            if d != INF:
                cnt += 1; total += d
        out.append(f"{cnt} {total}")
    return out

def main():
    name = os.listdir("/input")[0]
    data = list(map(int, open("/input/" + name, "rb").read().split()))
    os.makedirs("/output", exist_ok=True)
    open("/output/" + name[:-2] + "out", "w").write("\n".join(solve(data)) + "\n")

if __name__ == "__main__":
    main()
