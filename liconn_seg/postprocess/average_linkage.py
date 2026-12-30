"""Average-linkage agglomeration of a signed graph (GASP "HC-Avg", Bailoni et al., CVPR 2022), on a fragment graph.

Every voxel edge e between two clusters has signed weight w_e = a_e - beta (GASP: beta = 0.5, short- and long-range
offsets alike). The interaction of two clusters is the AVERAGE of w_e over ALL voxel edges between them, recomputed
after every merge (so it is the mean over their whole current boundary, not over the first fragment pair). Repeatedly
merge the pair with the highest interaction while it is positive (no cannot-link constraints: GASP reports HC-Avg
and HCC-Avg as tied on CREMI). As with GASP's `is_mergeable_edge`, two clusters linked only by long-range edges
(not touching) are not merged until they touch; their long-range edges still count in the average once they do.

Input per fragment pair: sums and counts of the short- and long-range voxel-pair affinities (CountAffAgglom).
"""
from __future__ import annotations

import heapq

import numpy as np


def average_linkage(nodes, u, v, s_short, n_short, s_long, n_long, beta: float = 0.5) -> np.ndarray:
    """Return a Volara LUT (2 x N: fragment, segment) for `nodes`. Missing values must be 0."""
    adj: dict[int, dict[int, list[float]]] = {int(x): {} for x in nodes}
    for a, b, ss, ns, sl, nl in zip(u.tolist(), v.tolist(), s_short.tolist(), n_short.tolist(),
                                    s_long.tolist(), n_long.tolist()):
        if a == b:
            continue
        e = adj[a].get(b)
        if e is None:
            e = [0.0, 0.0, 0.0]  # sum of affinities, number of voxel edges, number of short-range voxel edges
            adj[a][b] = e
            adj[b][a] = e
        e[0] += ss + sl
        e[1] += ns + nl
        e[2] += ns

    def w(e):
        return e[0] / e[1] - beta

    heap = [(-w(e), a, b, e[1]) for a, nb in adj.items() for b, e in nb.items() if a < b and e[2] > 0]
    heapq.heapify(heap)
    parent = {x: x for x in adj}
    while heap:
        negw, a, b, n = heapq.heappop(heap)
        if -negw <= 0:
            break
        e = adj.get(a, {}).get(b)
        if e is None or e[1] != n:  # stale: a cluster was merged away or the pair's edges changed since the push
            continue
        if len(adj[a]) < len(adj[b]):
            a, b = b, a  # merge the smaller neighbourhood (b) into a
        parent[b] = a
        del adj[a][b]
        for k, eb in adj.pop(b).items():
            if k == a:
                continue
            del adj[k][b]
            ea = adj[a].get(k)
            if ea is None:
                ea = [0.0, 0.0, 0.0]
                adj[a][k] = ea
                adj[k][a] = ea
            ea[0] += eb[0]
            ea[1] += eb[1]
            ea[2] += eb[2]
            if ea[2] > 0:
                heapq.heappush(heap, (-w(ea), min(a, k), max(a, k), ea[1]))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    frags = np.array(sorted(parent), dtype=np.int64)
    return np.array([frags, [root(int(f)) for f in frags]], dtype=np.int64)


def _brute_force(nodes, u, v, s_short, n_short, s_long, n_long, beta=0.5):
    """Reference for tests: recompute every cluster pair's average from the original edges at each step."""
    lab = {int(x): int(x) for x in nodes}
    while True:
        tot = {}
        for a, b, ss, ns, sl, nl in zip(u, v, s_short, n_short, s_long, n_long):
            ca, cb = lab[int(a)], lab[int(b)]
            if ca == cb:
                continue
            k = (min(ca, cb), max(ca, cb))
            t = tot.setdefault(k, [0.0, 0.0, 0.0])
            t[0] += ss + sl
            t[1] += ns + nl
            t[2] += ns
        cand = [(t[0] / t[1] - beta, k) for k, t in tot.items() if t[2] > 0]
        if not cand:
            break
        best, (ca, cb) = max(cand)
        if best <= 0:
            break
        for x in lab:
            if lab[x] == cb:
                lab[x] = ca
    return lab
