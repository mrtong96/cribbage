"""compat_leaf against the original kernel (weights off) and against values_at, leaf by leaf."""
import sys
import numpy as np
sys.path.insert(0, '/Users/mtong/src/cribbage')
sys.path.insert(0, '/Users/mtong/src/cribbage/version_6/runs')
import compat_leaf  # noqa: E402
from version_6.src.model import alternate, boundary, solver  # noqa: E402
from version_6.src.jit import indexing  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import CRAMPED  # noqa: E402

size = CRAMPED
flat, tab = alternate.window_of(size, 5)
lay = flat.layout
fast = solver.Compiled(flat, {}, tabulate=tab, dtype=np.float64)
for _ in range(60):
    fast.iterate()
reach = fast.belief
kw, k_at = compat_leaf.leaf_weights(tab, lay)

original = np.zeros_like(fast.leafv)
tab.resolve(reach, original)
off = compat_leaf.Joint(tab, None, kw, np.full_like(k_at, -1))
got = np.zeros_like(fast.leafv)
off.resolve(reach, got)
print('(a) weights off vs original kernel: identical' if np.array_equal(got, original)
      else f'(a) MISMATCH, worst {np.abs(got - original).max():.3e}')

on = compat_leaf.Joint(tab, None, kw, k_at)
mine = np.zeros_like(fast.leafv)
on.resolve(reach, mine)
print(f'    weights on: {np.mean(mine != original):.2%} of leaf cells change')

one, two = tab.room[0], tab.room[1]
room = boundary.room_for(size)
leaves = [index for index, node in enumerate(lay.nodes) if node.leaf]
rng = np.random.default_rng(0)
picked = [at for at in rng.permutation(len(leaves)) if tab.told[at] >= 0][:60]
worst, rows_checked = 0.0, 0
for at in picked:
    index, node = leaves[at], lay.nodes[leaves[at]]
    told = int(tab.told[at])
    holder = 1 - told
    belief = np.zeros(indexing.count(size, indexing.PEGGING, 1))
    live = np.flatnonzero(lay.keep[index][told])
    belief[live] = reach[told, lay.rows(index, told)]
    pr = np.flatnonzero(lay.keep[index][PONE])
    dc = np.flatnonzero(lay.keep[index][DEALER])
    base = int(tab.base_at[at])
    block = mine[base:base + pr.size * dc.size].reshape(pr.size, dc.size)
    holder_rows = pr if holder == PONE else dc
    for r, p in enumerate(holder_rows[:6]):
        weights = list(boundary.flat_weights(size))
        weights[1] = belief * kw[k_at[at] + p * one.shape[0]: k_at[at] + (p + 1) * one.shape[0]]
        full = boundary.values_at(size, node, tuple(weights), room)
        want = full[np.ix_(pr, dc)]
        have, need = (block[r], want[r]) if holder == PONE else (block[:, r], want[:, r])
        if have.size:
            worst = max(worst, float(np.abs(have - need).max()))
        rows_checked += 1
print(f'(b) {rows_checked} two-card rows over {len(picked)} leaves vs values_at with that row\'s '
      f'own belief: worst {worst:.2e}')
