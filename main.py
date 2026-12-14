"""Exact minimum vertex cover sizes for a batch of undirected graphs.

Reads the batch from the single /input/<id>.in file and writes one integer
per graph to /output/<id>.out (falling back to stdin/stdout when /input is
absent, for the public sample check). Standard library only.

Method: each graph is split into connected components over adjacency
bitmasks (duplicate edges collapse into the mask). A component is solved
exactly by a budgeted branch and bound: a greedy cover gives an upper
bound, a greedy maximal matching a lower bound, and a decision search
answers "is there a cover of size at most k?" for k descending from the
upper bound. The search branches on a maximum-degree vertex v -- either v
joins the cover (budget k-1) or every neighbour of v does (budget
k-degree) -- with degree-0 vertices dropped, leaves forcing their
neighbour into the cover, the matching bound pruning hopeless budgets,
and failed (mask, budget) states memoised. The first k that fails, plus
one, is the exact minimum.
"""

import os
import sys


def solve_graph(n, adj):
    """Minimum vertex cover size of the graph given by adjacency masks."""
    total = 0
    unseen = (1 << n) - 1
    for v in range(n):
        if adj[v] == 0:
            unseen &= ~(1 << v)  # isolated vertices are never needed
    while unseen:
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                bit = f & -f
                nxt |= adj[bit.bit_length() - 1]
                f ^= bit
            frontier = nxt & unseen & ~comp
            comp |= frontier
        unseen &= ~comp
        total += solve_component(comp, adj)
    return total


def greedy_cover_size(comp, adj):
    """Upper bound: max-degree greedy cover, redundant vertices stripped."""
    mask = comp
    cover = []
    while mask:
        pick = -1
        pick_deg = 0
        m = mask
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            m ^= bit
            deg = (adj[v] & mask).bit_count()
            if deg > pick_deg:
                pick, pick_deg = v, deg
        if pick_deg == 0:
            break
        cover.append(pick)
        mask &= ~(1 << pick)
    cover_set = set(cover)
    for v in cover:
        nbrs = adj[v] & comp
        if all((u in cover_set) for u in range(40) if nbrs >> u & 1):
            cover_set.discard(v)
    # Second incumbent: complement of a greedy maximal independent set
    # (minimum-degree vertices first). Take whichever cover is smaller.
    mask = comp
    independent = 0
    while mask:
        pick = -1
        pick_deg = 99
        m = mask
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            m ^= bit
            deg = (adj[v] & mask).bit_count()
            if deg < pick_deg:
                pick, pick_deg = v, deg
        independent += 1
        mask &= ~(1 << pick) & ~adj[pick]
    return min(len(cover_set), comp.bit_count() - independent)


def matching_bound(mask, adj):
    """Lower bound: size of a greedy maximal matching inside mask."""
    count = 0
    used = 0
    m = mask
    while m:
        bit = m & -m
        v = bit.bit_length() - 1
        m ^= bit
        if used & bit:
            continue
        nbrs = adj[v] & mask & ~used
        if nbrs:
            used |= bit | (nbrs & -nbrs)
            count += 1
    return count


def solve_component(comp, adj):
    upper = greedy_cover_size(comp, adj)
    lower = matching_bound(comp, adj)
    failed = {}  # mask -> largest budget proven infeasible

    def feasible(mask, k):
        # Reductions: isolated vertices vanish; a leaf forces its only
        # neighbour into the cover.
        while True:
            if k < 0:
                return False
            if not mask:
                return True
            reduced = False
            m = mask
            while m:
                bit = m & -m
                m ^= bit
                if not mask & bit:
                    continue
                v = bit.bit_length() - 1
                nbrs = adj[v] & mask
                if nbrs == 0:
                    mask &= ~bit
                    reduced = True
                elif nbrs & (nbrs - 1) == 0:
                    mask &= ~bit
                    mask &= ~nbrs
                    k -= 1
                    reduced = True
                    if k < 0:
                        return False
            if not reduced:
                break
        if not mask:
            return True
        if failed.get(mask, -1) >= k:
            return False
        if matching_bound(mask, adj) > k:
            failed[mask] = max(failed.get(mask, -1), k)
            return False
        # Branch on a maximum-degree vertex.
        pick = -1
        pick_deg = -1
        pick_nbrs = 0
        m = mask
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            m ^= bit
            nbrs = adj[v] & mask
            deg = nbrs.bit_count()
            if deg > pick_deg:
                pick, pick_deg, pick_nbrs = v, deg, nbrs
        rest = mask & ~(1 << pick)
        if pick_deg > k:
            # Taking all neighbours would bust the budget: v must be in.
            ok = feasible(rest, k - 1)
        else:
            ok = feasible(rest, k - 1) or feasible(rest & ~pick_nbrs, k - pick_deg)
        if not ok:
            failed[mask] = max(failed.get(mask, -1), k)
        return ok

    k = upper - 1
    while k >= lower and feasible(comp, k):
        upper = k
        k -= 1
    return upper


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(solve_graph(n, adj)))
    return "\n".join(out) + "\n"


def main():
    names = []
    if os.path.isdir("/input"):
        names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        result = solve_batch(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
