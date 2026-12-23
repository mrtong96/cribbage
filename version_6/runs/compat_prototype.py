"""Prototype: card removal between the seats, as a weight on every leaf entry (DESIGN.md §4.6b)."""
import sys, time
from math import comb
import numpy as np
from version_6.src.model import alternate, head, solver
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import CRAMPED

SIZE = CRAMPED


def counts(size, laid_ranks, held_classes, laid_n):
    """Rank-count matrix of each row's whole keep: the held class plus what the seat laid."""
    table = head.ranks_of(size, laid_n)
    out = np.zeros((len(held_classes), size.ranks), dtype=np.int64)
    for i, cls in enumerate(held_classes):
        for r in tuple(table[cls]) + tuple(laid_ranks):
            out[i, r] += 1
    return out


def ratio_table(size):
    """`C(S - a, b) / C(S, b)`, zero where either count is more than the deck has of a rank."""
    s, wide = size.suits, max(size.suits, size.kept) + 1
    t = np.zeros((wide, wide))
    for a in range(s + 1):
        for b in range(s + 1):
            t[a, b] = comb(s - a, b) / comb(s, b) if b <= s - a else 0.0
    return t


def pair_weight(P, D, t):
    """c(p, d) = prod over ranks of C(S - p_r, d_r) / C(S, d_r): the joint deal over the product."""
    return np.prod(t[P[:, None, :], D[None, :, :]], axis=2)


def build(flat, prior, dtype=np.float64):
    lay, size, t = flat.layout, flat.layout.size, ratio_table(flat.layout.size)
    root = lay.root
    P = counts(size, (), np.flatnonzero(lay.keep[root][PONE]), 0)
    D = counts(size, (), np.flatnonzero(lay.keep[root][DEALER]), 0)
    Z = float(prior[PONE] @ pair_weight(P, D, t) @ prior[DEALER])
    #: offsets as `Flat.place_leaves` lays them; `flat.leaf_at` is only filled once a `Compiled`
    #: has been built, so reading it before then puts every leaf at zero
    starts, total = {}, 0
    for index in range(flat.leafy.shape[0]):
        if flat.leafy[index]:
            starts[index] = total
            total += int(flat.wid[index, 0]) * int(flat.wid[index, 1])
    w = np.zeros(total, dtype=dtype)
    for index, node in enumerate(lay.nodes):
        if not node.leaf:
            continue
        P = counts(size, node.laid[PONE], np.flatnonzero(lay.keep[index][PONE]), len(node.laid[PONE]))
        D = counts(size, node.laid[DEALER], np.flatnonzero(lay.keep[index][DEALER]),
                   len(node.laid[DEALER]))
        c = (pair_weight(P, D, t) / Z).ravel()
        at = starts[index]
        w[at:at + c.size] = c
    return w, Z


class Weighted:
    """A tabulate whose leaves come out scaled by the pair weight."""

    def __init__(self, inner, weight):
        self.inner, self.weight = inner, weight

    def resolve(self, reach, leafv, report=None):
        self.inner.resolve(reach, leafv, report)
        leafv[:self.weight.size] *= self.weight

    def __getattr__(self, name):
        return getattr(self.inner, name)


def solve(flat, tab, prior, steps):
    fast = solver.Compiled(flat, {}, prior=prior, tabulate=tab)
    for _ in range(steps):
        fast.iterate()
    return fast


def grade(flat, tab, prior, sums):
    judge = solver.Compiled(flat, {}, prior=prior, tabulate=tab)
    judge.sums[:] = sums
    return judge.exploitability()


if __name__ == '__main__':
    steps = [int(a) for a in sys.argv[1:]] or [240, 1000]
    t0 = time.time()
    flat, tab = alternate.window_of(SIZE, 5)
    print(f'window {time.time() - t0:.0f}s', flush=True)
    got = alternate.alternate(SIZE, rounds=3, steps=240, window=(flat, tab))
    prior = alternate.priors_of({s: got[-1].tables[s].keeps for s in (PONE, DEALER)},
                                flat.root_class)
    weight, Z = build(flat, prior)
    print(f'prior from 3 rounds; pair weight: Z {Z:.4f}, range {weight.min():.3f}-{weight.max():.3f}'
          f', {np.mean(weight == 0):.1%} of leaf cells impossible', flush=True)
    true = Weighted(tab, weight)
    for n in steps:
        plain = solve(flat, tab, prior, n)
        joint = solve(flat, true, prior, n)
        for name, s in (('plain', plain), ('joint', joint)):
            own = grade(flat, tab if name == 'plain' else true, prior, s.sums)
            real = grade(flat, true, prior, s.sums)
            print(f'{n:5d} steps  {name}-trained: in its own game eps {own[0]:.4f}/{own[1]:.4f}'
                  f' value {own[2]:+.4f};  in the joint game eps {real[0]:.4f}/{real[1]:.4f} '
                  f'(sum {real[0] + real[1]:.4f}) value {real[2]:+.4f}', flush=True)
        a, b = plain.sums, joint.sums
        print(f'       {time.time() - t0:.0f}s', flush=True)
