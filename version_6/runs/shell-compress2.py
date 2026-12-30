"""
The end-game boards against each other, for formats that store many (DESIGN.md §4.6b): diff trees
over the models, a per-decision dictionary of the mixtures they use, and what each model discards
from the same six cards.

Five models: r16 (the EV model) and the four settled boards. Strategy figures are weighted by
r16's own self-play reach, as in `shell-compress.py`; a "row" is one acting class at one window
node, the unit a strategy stores.

  A. **diff trees.** Every pair of models' sparse diff (rows whose TV passes `EPS`, at 4 B an index
     and 2 B an action), then three layouts: every board diffed from r16; r16 -> 120-120 -> the
     rest; and the cheapest tree over all five (a minimum spanning tree);
  B. **a dictionary a row.** Each row's five mixtures clustered within `EPS` TV: how many distinct
     ones a row needs, which models share them, and what storing each distinct mixture once (r16's
     already held) plus a per-board index costs -- and how the count grows as boards are added;
  C. **the discard.** Each model's own choice (`discard.choose`, the served price: pairs, the
     board's spread and `W`) on the same sampled hands, per seat: how often each pair of models
     keeps different cards, and how many distinct keeps a hand needs across the five.

    python version_6/runs/shell-compress2.py > version_6/runs/shell-compress2.log
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})

import collections  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit import cfr  # noqa: E402
from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import alternate, discard, fitted, solver, window  # noqa: E402
from version_6.src.rules import deck  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
BOARDS = {(120, 120): 5, (119, 120): 5, (120, 119): 5, (118, 120): 4}
EPS = (0.01, 0.05)
HANDS = 2000


def path_of(board, played):
    return RUNS / 'boards-removal' / f'standard-removal-b{board[0]}-{board[1]}-r{played:02d}.npz'


@njit(cache=True)
def pair_tv(at, n_acts, a, b, out):
    for r in range(at.shape[0]):
        tv = 0.0
        for s in range(n_acts[r]):
            tv += abs(a[at[r] + s] - b[at[r] + s])
        out[r] = 0.5 * tv


@njit(cache=True)
def cluster(at, n_acts, models, eps, k_out, code_out):
    """Each row's models grouped greedily within `eps` TV of a group's first member."""
    count = models.shape[0]
    reps = np.zeros(count, dtype=np.int64)
    for r in range(at.shape[0]):
        k = 0
        code = 0
        for m in range(count):
            found = -1
            for g in range(k):
                tv = 0.0
                for s in range(n_acts[r]):
                    tv += abs(models[m, at[r] + s] - models[reps[g], at[r] + s])
                if 0.5 * tv <= eps:
                    found = g
                    break
            if found < 0:
                reps[k] = m
                found = k
                k += 1
            code = code * count + found
        k_out[r] = k
        code_out[r] = code


@njit(cache=True)
def acting_rows(order, leafy, turn, off, wid, acts_n, reg_at, reach, at, n_acts, weight):
    row = 0
    for k in range(order.shape[0]):
        index = order[k]
        cols = acts_n[index]
        if leafy[index] or cols == 0:
            continue
        mine = turn[index]
        other = 0.0
        for c in range(wid[index, 1 - mine]):
            other += reach[1 - mine, off[index, 1 - mine] + c]
        for c in range(wid[index, mine]):
            at[row] = reg_at[index] + c * cols
            n_acts[row] = cols
            weight[row] = reach[mine, off[index, mine] + c] * other
            row += 1
    return row


def mst(cost):
    """Prim's tree over a symmetric cost matrix: its total and its edges."""
    n = cost.shape[0]
    inside, edges, total = {0}, [], 0.0
    while len(inside) < n:
        best = min(((cost[i, j], i, j) for i in inside for j in range(n) if j not in inside))
        total += best[0]
        edges.append((best[1], best[2]))
        inside.add(best[2])
    return total, edges


def main():
    began = time.perf_counter()
    was = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    layout = solver.Layout(S, window.PLIES)
    f = solver.Flat(layout)
    prior = alternate.priors_of({seat: was.tables[seat].keeps for seat in (PONE, DEALER)},
                                f.root_class)
    ev = np.ascontiguousarray(was.sigma, dtype=np.float64)
    reach = np.zeros((2, f.total))
    buf = np.zeros(int(f.wid.max()) + 1)
    cfr.forward(f.order, f.leafy, f.turn, f.off, f.wid, f.acts_n, f.reg_at, f.steps, ev,
                f.kid_at, f.kid_n, f.kid_to, f.kid_slot, f.kid_carry,
                f.pass_to, f.reset_to, f.pass_carry, f.reset_carry, f.goflag,
                f.carry_at, f.carry_n, f.carry_row, f.carry_to,
                reach, prior[PONE], prior[DEALER], f.root, buf, buf.copy())
    rows = int(sum(int(f.wid[i, f.turn[i]]) for i in range(len(f.order))
                   if not f.leafy[i] and f.acts_n[i] > 0))
    at, n_acts, weight = (np.zeros(rows, dtype=np.int64), np.zeros(rows, dtype=np.int64),
                          np.zeros(rows))
    acting_rows(f.order, f.leafy, f.turn, f.off, f.wid, f.acts_n, f.reg_at, reach, at, n_acts,
                weight)
    share = weight / weight.sum()
    names = ['ev'] + [f'{b[0]}-{b[1]}' for b in BOARDS]
    models = np.zeros((len(names), ev.size), dtype=np.float32)
    models[0] = ev
    for i, (board, played) in enumerate(BOARDS.items(), start=1):
        models[i] = np.load(path_of(board, played))['sigma']
    del ev
    print(f'{rows:,} acting rows, five models loaded in {time.perf_counter() - began:.0f}s',
          flush=True)

    # A. diff trees
    n = len(names)
    tv = np.zeros(rows)
    sizes = {eps: np.zeros((n, n)) for eps in EPS}
    moved = {eps: np.zeros((n, n)) for eps in EPS}
    for i in range(n):
        for j in range(i + 1, n):
            pair_tv(at, n_acts, models[i], models[j], tv)
            for eps in EPS:
                keep = tv > eps
                size = (4 * keep.sum() + 2 * n_acts[keep].sum()) / 2**20
                sizes[eps][i, j] = sizes[eps][j, i] = size
                moved[eps][i, j] = moved[eps][j, i] = share[keep].sum()
    for eps in EPS:
        print(f'\nA. sparse diffs at TV > {eps}: MiB (upper) and share of play moved (lower)')
        print('          ' + ' '.join(f'{x:>8}' for x in names))
        for i in range(n):
            print(f'{names[i]:>9} ' + ' '.join(
                f'{(sizes[eps][i, j] if j > i else moved[eps][i, j]) if j != i else 0:8.3f}'
                if j != i else f'{"--":>8}' for j in range(n)))
        star = sizes[eps][0, 1:].sum()
        canon = sizes[eps][0, 1] + sizes[eps][1, 2:].sum()
        total, edges = mst(sizes[eps])
        print(f'   every board from r16: {star:.1f} MiB; r16 -> 120-120 -> the rest: {canon:.1f} MiB; '
              f'cheapest tree: {total:.1f} MiB via ' +
              ', '.join(f'{names[a]}->{names[b]}' for a, b in edges), flush=True)

    # B. a dictionary a row
    for eps in EPS:
        k = np.zeros(rows, dtype=np.int64)
        code = np.zeros(rows, dtype=np.int64)
        cluster(at, n_acts, models, eps, k, code)
        print(f'\nB. distinct mixtures a row needs across the five models, within TV {eps}')
        for count in range(1, n + 1):
            print(f'   {count}: {np.mean(k == count):.3f} of rows, {share[k == count].sum():.3f} '
                  'of play')
        bits = np.ceil(np.log2(np.maximum(k, 1))).astype(np.int64)
        index_bytes = np.where(k > 1, 4 + np.ceil((n - 1) * bits / 8), 0)
        extra = np.where(k > 1, (k - 1) * n_acts * 2, 0)
        dict_size = (index_bytes.sum() + extra.sum()) / 2**20
        print(f'   a dictionary (r16 held; the other mixtures once, a {n - 1}-board index): '
              f'{dict_size:.1f} MiB for all four boards')
        patterns = collections.Counter()
        for c, w in zip(code[k > 1], share[k > 1]):
            patterns[int(c)] += w
        print('   which models share a mixture, by share of play (digits: r16, then '
              + ', '.join(names[1:]) + '; equal digits share one):')
        for c, w in patterns.most_common(8):
            digits, x = [], c
            for _ in range(n):
                digits.append(x % n)
                x //= n
            print(f'     {"".join(str(d) for d in reversed(digits))}  {w:.3f}')
        growth = []
        for m in range(2, n + 1):
            km = np.zeros(rows, dtype=np.int64)
            cluster(at, n_acts, np.ascontiguousarray(models[:m]), eps, km, code)
            growth.append(f'{m - 1} board(s) {share @ km:.2f} ({km.mean():.2f} by row)')
        print('   mean distinct mixtures a row, weighted by play, as boards are added: '
              + '; '.join(growth), flush=True)
    del models

    # C. the discard
    held = np.load(RUNS / 'wblind-standard-removal-r16.npz')
    drawn = lattice.Outcomes(S, held['joint'], held['first'], int(held['hands']))
    absolute = lattice.objective(lattice.solved(drawn, drawn), S)
    deck.seed(13)
    deals = [deck.deal(S)[0] for _ in range(HANDS)]
    room = discard.counting_room(S)
    choices = {seat: [] for seat in (PONE, DEALER)}
    began_c = time.perf_counter()
    for name in names:
        if name == 'ev':
            got, extra = was, {}
        else:
            board = tuple(int(x) for x in name.split('-'))
            got = fitted.load(str(path_of(board, BOARDS[board])), S, board=board, table=absolute)
            extra = {'spread': got.spread, 'table': got.table, 'board': board}
        for seat in (PONE, DEALER):
            picks = []
            for deal in deals:
                hand = deal.pone if seat == PONE else deal.dealer
                keep, _ = discard.choose(S, hand, seat, got.pairs, got.axes, room=room,
                                         tables=got.tables[1 - seat], **extra)
                picks.append(tuple(sorted(int(c) for c in keep)))
            choices[seat].append(picks)
        print(f'   {name}: {2 * HANDS} discards chosen, {time.perf_counter() - began_c:.0f}s',
              flush=True)
    for seat in (PONE, DEALER):
        picks = choices[seat]
        print(f'\nC. {"pone" if seat == PONE else "dealer"} discards on {HANDS} hands: share kept '
              'differently, each pair of models')
        print('          ' + ' '.join(f'{x:>8}' for x in names))
        for i in range(n):
            print(f'{names[i]:>9} ' + ' '.join(
                f'{np.mean([a != b for a, b in zip(picks[i], picks[j])]):8.3f}' if j != i
                else f'{"--":>8}' for j in range(n)))
        distinct = [len(set(col)) for col in zip(*picks)]
        boards_only = [len(set(col[1:])) for col in zip(*picks)]
        print('   distinct keeps a hand needs across all five: ' + ', '.join(
            f'{c}: {distinct.count(c) / HANDS:.3f}' for c in range(1, n + 1)) +
            '; across the four boards alone: ' + ', '.join(
            f'{c}: {boards_only.count(c) / HANDS:.3f}' for c in range(1, n)), flush=True)
    print(f'\ndone in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
