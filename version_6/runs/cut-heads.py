"""
The value of knowing the cut inside the window, read exactly (DESIGN.md §4.6b).

The head plays plies one to five without the starter. Here each starter rank gets a head of its own:
the one-deck window conditioned on that rank (`Tabulated.condition`, `model/removal.py`), solved
for the same 240 steps r16's was, against **r16's own keep prior**. The discard comes before the cut,
so the keeps a seat arrives with are r16's whatever the cut turns out to be, and only the deal
weights move.

**Scored, not sampled.** In each rank's game every profile is valued exactly, as `exploitability`
values one: the strategy settled, the boundary re-solved against the reach it implies, and settled
again. A profile here is a cross: one head on the pone's nodes and another on the dealer's. Three
heads meet in each game:

  * `cut`, solved knowing the rank;
  * `r16`, the shipped head, solved blind;
  * `blind`, solved blind here, from the same prior and for the same steps as `cut`. It separates
    what knowing the cut is worth from what a fresh solve against r16's final prior is worth.
    r16's own head was solved against round fifteen's keeps, not its own.

The cut's value in rank `s`'s game is `v(cut, X) - v(X, X)` as the pone and `v(X, X) - v(X, cut)` as
the dealer, against `X` = `blind` (the clean reading) and `X` = `r16` (what it would add to the
shipped bot). Ranks are weighted by how often the model's own deals reach them.

    solve:     cut-heads.py solve --ranks blind 0 1 2 3 4 5
               cut-heads.py solve --ranks 6 7 8 9 10 11 12
    evaluate:  cut-heads.py evaluate
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit import cfr  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver, window  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
MODEL = RUNS / 'standard-removal-r16.npz'
INTO = RUNS / 'cut-heads'
STEPS = 240
#: Elo per point a hand, for one player across both seats (`tools/occupancy.py`)
ELO = 101.0
RANKS = 'A23456789TJQK'

_began = time.perf_counter()


def say(line: str) -> None:
    print(f'{line}   {time.perf_counter() - _began:.0f}s', flush=True)


def _label(rank) -> str:
    return 'blind' if rank is None else RANKS[rank]


def _built():
    """The window once, r16 and its prior: everything a rank's solve or scoring shares."""
    layout = solver.Layout(STANDARD, window.PLIES)
    flat = solver.Flat(layout)
    tab = boundary.Tabulated(layout, removal=True)
    got = fitted.load(str(MODEL), STANDARD)
    prior = alternate.priors_of({seat: got.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    say(f'window built: {tab.pair.size:,} leaf cells; r16 holds {len(got.sigma):,} actions')
    return layout, flat, tab, got, prior


def _game(layout, flat, tab, prior, rank):
    started = time.perf_counter()
    tab.condition(layout, rank)
    out = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tab)
    say(f'  {_label(rank)}: conditioned in {time.perf_counter() - started:.0f}s, '
        f'deals weighted {1.0 / out.scale:.5f}')
    return out


def _average(solve) -> np.ndarray:
    """The average strategy, normalised, which is what converges and what a head serves."""
    f = solve.flat
    out = np.zeros(f.act_total, dtype=np.float64)
    cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps, solve.sums, out)
    return out


def solve(ranks) -> None:
    INTO.mkdir(exist_ok=True)
    layout, flat, tab, _, prior = _built()
    for rank in ranks:
        path = INTO / f'{_label(rank)}.npz'
        if path.exists():
            say(f'  {_label(rank)}: already solved, {path.name}')
            continue
        fast = _game(layout, flat, tab, prior, rank)
        for step in range(1, STEPS + 1):
            fast.iterate()
            if step % 60 == 0:
                say(f'  {_label(rank)}: step {step}')
        pone, dealer, value = fast.exploitability()
        say(f'  {_label(rank)}: epsilon pone {pone:.5f} dealer {dealer:.5f} value {value:+.5f}')
        sigma = _average(fast).astype(np.float32)
        np.savez_compressed(path, sigma=sigma, epsilon=np.array([pone, dealer]),
                            value=np.array(value), rank=np.array(-1 if rank is None else rank),
                            mass=np.array(1.0 / fast.scale))
        del fast


def _owner(flat) -> np.ndarray:
    """Which seat acts at every action slot, so a cross can take each seat's head from a profile."""
    out = np.full(flat.act_total, -1, dtype=np.int8)
    for index in range(len(flat.turn)):
        size = int(flat.wid[index, flat.turn[index]]) * int(flat.acts_n[index])
        if size:
            start = int(flat.reg_at[index])
            out[start:start + size] = flat.turn[index]
    return out


def _cross(game, owner, pone, dealer) -> float:
    """`v(pone's head, dealer's head)` in this game, self-consistent as `exploitability` reads."""
    mixed = np.where(owner == PONE, pone, dealer)
    game._settle(mixed)
    game.tabulate.resolve(game.reach, game.leafv, scale=game.scale)
    return game._settle(mixed)


def evaluate() -> None:
    layout, flat, tab, got, prior = _built()
    owner = _owner(flat)
    shipped = np.asarray(got.sigma, dtype=np.float64)
    blind = np.load(INTO / 'blind.npz')['sigma'].astype(np.float64)
    rows = []
    for rank in range(STANDARD.ranks):
        held = np.load(INTO / f'{_label(rank)}.npz')
        cut = held['sigma'].astype(np.float64)
        game = _game(layout, flat, tab, prior, rank)
        heads = {'cut': cut, 'r16': shipped, 'blind': blind}
        v = {(a, b): _cross(game, owner, heads[a], heads[b]) for a in heads for b in heads}
        row = {'rank': rank, 'mass': 1.0 / game.scale, 'epsilon': held['epsilon'].sum()}
        for against in ('blind', 'r16'):
            row[f'pone_{against}'] = v[('cut', against)] - v[(against, against)]
            row[f'dealer_{against}'] = v[(against, against)] - v[(against, 'cut')]
        row['r16_vs_blind'] = (v[('blind', 'r16')] - v[('r16', 'r16')]
                               + v[('r16', 'r16')] - v[('r16', 'blind')])
        rows.append(row)
        say(f'  {_label(rank)}: cut over blind pone {row["pone_blind"]:+.4f} dealer '
            f'{row["dealer_blind"]:+.4f}; over r16 pone {row["pone_r16"]:+.4f} dealer '
            f'{row["dealer_r16"]:+.4f}; epsilon {row["epsilon"]:.4f}')
        del game
    mass = np.array([row['mass'] for row in rows])
    share = mass / mass.sum()
    print('\nweighted over the cut ranks, points a hand (pone, dealer, a player across both seats):',
          flush=True)
    for against in ('blind', 'r16'):
        pone = float(share @ [row[f'pone_{against}'] for row in rows])
        dealer = float(share @ [row[f'dealer_{against}'] for row in rows])
        both = (pone + dealer) / 2
        print(f'  cut over {against:<5}  pone {pone:+.4f}  dealer {dealer:+.4f}  '
              f'a player {both:+.4f}  ({both * ELO:+.2f} Elo)', flush=True)
    fresh = float(share @ [row['r16_vs_blind'] for row in rows]) / 2
    print(f'  a fresh blind solve over r16, a player {fresh:+.4f} ({fresh * ELO:+.2f} Elo)',
          flush=True)
    np.savez(INTO / 'evaluated.npz', **{key: np.array([row[key] for row in rows])
                                         for key in rows[0]})


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('phase', choices=('solve', 'evaluate'))
    ask.add_argument('--ranks', nargs='*', default=[],
                     help='rank indices 0-12 to solve, and `blind` for the control')
    got = ask.parse_args()
    if got.phase == 'solve':
        ranks = [None if one == 'blind' else int(one) for one in got.ranks]
        if not ranks or any(one is not None and not 0 <= one < STANDARD.ranks for one in ranks):
            ask.error('--ranks takes indices 0-12 and `blind`')
        solve(ranks)
    else:
        evaluate()
    say('done')


if __name__ == '__main__':
    main()
