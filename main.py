# Minimum vertex cover, exact, for graphs up to 40 vertices.
#
# The answer is N - alpha(G), where alpha is the maximum independent set
# size. alpha(G) is the maximum clique size of the complement graph, so
# the core solver is a Tomita-style branch and bound (BBMC) on the
# complement: candidate vertices live in a Python int bitmask, each node
# greedily colors the candidate set, and the color numbers are an upper
# bound that prunes the search. A greedy independent set seeds the lower
# bound; when the root coloring leaves a wide gap on a sparse graph, a
# stronger min-degree greedy raises the bound before branching.
#
# Two cheap structures are handled before branching, because they are
# exactly where plain clique search is slow: graphs with many leaves or
# isolated vertices get leaf reductions (a leaf is always in some maximum
# independent set, so take it and drop its neighbor) plus a split into
# connected components, and a sparse component that turns out bipartite
# is finished directly by Koenig's theorem (min cover = max matching,
# found with augmenting paths).
#
# I/O follows the grader contract: read the single <id>.in file in
# /input, write one answer per graph to /output/<id>.out. Stdin and
# stdout are not used. Duplicate edges are harmless: adjacency is a
# bitmask, so setting an already-set bit changes nothing.

import os


def _bbmc(adj, cadj, comp, degs):
    """Alpha of the induced subgraph on vertex mask `comp`, by maximum
    clique branch and bound on the complement adjacency `cadj`."""
    # Greedy independent set, lowest degree first: lower bound for alpha.
    if comp.bit_count() == len(adj):
        order = sorted(range(len(adj)), key=degs.__getitem__)
    else:
        order = []
        m = comp
        while m:
            lsb = m & -m
            order.append(lsb.bit_length() - 1)
            m ^= lsb
        order.sort(key=degs.__getitem__)
    best = 0
    blocked = 0
    for v in order:
        if not (blocked >> v) & 1:
            best += 1
            blocked |= adj[v] | (1 << v)
    best = [best]

    def expand(size, p, verts=None, colors=None):
        if verts is None:
            # Greedy coloring of candidates p in the complement graph.
            # colors[i] bounds any clique inside verts[0..i] together
            # with the `size` vertices already chosen.
            verts = []
            colors = []
            uncolored = p
            color = 0
            while uncolored:
                color += 1
                avail = uncolored
                while avail:
                    lsb = avail & -avail
                    v = lsb.bit_length() - 1
                    verts.append(v)
                    colors.append(color)
                    uncolored ^= lsb
                    avail &= uncolored & ~cadj[v]
        # Branch in reverse color order, largest bound first.
        for i in range(len(verts) - 1, -1, -1):
            if size + colors[i] <= best[0]:
                return
            v = verts[i]
            new_p = p & cadj[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best[0]:
                best[0] = size + 1
            p ^= 1 << v

    # Color the root once; often this already proves the greedy bound
    # optimal (dense graphs, complete multipartite, planted covers).
    verts = []
    colors = []
    uncolored = comp
    color = 0
    while uncolored:
        color += 1
        avail = uncolored
        while avail:
            lsb = avail & -avail
            v = lsb.bit_length() - 1
            verts.append(v)
            colors.append(color)
            uncolored ^= lsb
            avail &= uncolored & ~cadj[v]
    if color <= best[0]:
        return best[0]
    # Wide gap on a not-too-dense graph: spend a little on a min-degree
    # greedy independent set, which is usually near-optimal there and
    # prunes far more than it costs. On dense graphs it does not pay.
    if color - best[0] >= 4 and sum(map(degs.__getitem__, order)) <= 14 * len(order):
        rem = comp
        cnt = 0
        while rem:
            bv = -1
            bd = 99
            m = rem
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                d = (adj[v] & rem).bit_count()
                if d < bd:
                    bd = d
                    bv = v
            cnt += 1
            rem &= ~(adj[bv] | (1 << bv))
        if cnt > best[0]:
            best[0] = cnt
            if color <= best[0]:
                return best[0]
    expand(0, comp, verts, colors)
    return best[0]


def _bipartite_cover(adj, comp):
    """Min vertex cover of the induced subgraph if it is bipartite
    (Koenig: equal to a maximum matching), else None."""
    side = [0, 0]
    rest = comp
    while rest:
        seed = rest & -rest
        frontier = seed
        seen = seed
        cur = 0
        side[0] |= seed
        while frontier:
            # An edge from the frontier into its own part means an
            # odd cycle: not bipartite.
            part = side[cur]
            f = frontier
            while f:
                lsb = f & -f
                if adj[lsb.bit_length() - 1] & part:
                    return None
                f ^= lsb
            nxt = 0
            f = frontier
            while f:
                lsb = f & -f
                nxt |= adj[lsb.bit_length() - 1]
                f ^= lsb
            nxt &= comp & ~seen
            cur ^= 1
            side[cur] |= nxt
            seen |= nxt
            frontier = nxt
        rest ^= seen

    # Maximum matching by Kuhn's augmenting-path algorithm.
    match_r = {}

    def try_augment(u, visited):
        nb = adj[u] & side[1]
        while nb:
            lsb = nb & -nb
            v = lsb.bit_length() - 1
            nb ^= lsb
            if v in visited:
                continue
            visited.add(v)
            if v not in match_r or try_augment(match_r[v], visited):
                match_r[v] = u
                return True
        return False

    matching = 0
    m = side[0]
    while m:
        lsb = m & -m
        u = lsb.bit_length() - 1
        m ^= lsb
        if try_augment(u, set()):
            matching += 1
    return matching


def cover_size(adj, n):
    """Minimum vertex cover size; adj[v] is v's neighbor bitmask."""
    if n == 0:
        return 0
    full = (1 << n) - 1
    degs = [a.bit_count() for a in adj]
    low = degs.count(0) + degs.count(1)
    if low < 2 and sum(degs) >= 2.2 * n:
        # Typical case: branch on the whole graph directly.
        cadj = [full ^ adj[v] ^ (1 << v) for v in range(n)]
        return n - _bbmc(adj, cadj, full, degs)

    # Leafy or very sparse: reductions first. Isolated vertices are
    # always taken into the independent set; a leaf is taken and its
    # only neighbor dropped. Repeat until neither exists.
    mask = full
    taken = 0
    while True:
        reduced = False
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            nb = adj[v] & mask
            if not nb:
                taken += 1
                mask ^= lsb
                reduced = True
            elif nb & (nb - 1) == 0:
                taken += 1
                mask &= ~(lsb | nb)
                reduced = True
                break
        if not reduced or not mask:
            break

    alpha = taken
    if mask:
        cadj = [mask ^ adj[v] ^ (1 << v) for v in range(n)]
        rest = mask
        while rest:
            # One connected component, by bitset frontier expansion.
            seed = rest & -rest
            comp = seed
            frontier = seed
            while frontier:
                nxt = 0
                f = frontier
                while f:
                    lsb = f & -f
                    nxt |= adj[lsb.bit_length() - 1]
                    f ^= lsb
                frontier = nxt & rest & ~comp
                comp |= frontier
            rest ^= comp
            # A sparse component may be bipartite; matching then beats
            # branching. Denser components go straight to BBMC.
            degsum = 0
            m = comp
            while m:
                lsb = m & -m
                degsum += (adj[lsb.bit_length() - 1] & comp).bit_count()
                m ^= lsb
            if degsum <= 3.5 * comp.bit_count():
                cov = _bipartite_cover(adj, comp)
                if cov is not None:
                    alpha += comp.bit_count() - cov
                    continue
            alpha += _bbmc(adj, cadj, comp, degs)
    return n - alpha


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    # All numbers at once; the edge loop then just walks the list.
    nums = list(map(int, data.split()))
    bit = [1 << i for i in range(40)]
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        # Pair up this graph's numbers with a zip over one iterator;
        # measurably faster than index arithmetic on dense inputs.
        it = iter(nums[pos:pos + 2 * m])
        pos += 2 * m
        for u, v in zip(it, it):
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        out.append(str(cover_size(adj, n)))
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
