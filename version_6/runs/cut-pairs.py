"""
Does knowing the cut move the play's equilibrium value -- on average, per pair, or for the discard?
(DESIGN.md §4.6b, after `runs/cut-heads.py`.)

The question decides where per-cut heads belong. The discard is before the cut, so what it prices a
pair of keeps against is the play's value **averaged over the cut given those keeps**,
`sum_s P(s | p, d) V_s[p, d]`. If that matches the blind head's `V[p, d]`, the alternation can keep
solving blind and only the shipped round needs per-cut heads.

Three readings, each per-cut against the blind control (same prior, same 240 steps):

  * **the game's value**: `sum_s Z_s v_s / sum_s Z_s` against `v`, the scalar the user asked about;
  * **per pair**: the cut-mixed `V` against the blind `V`, weighted by how often the model deals the
    pair, with `P(s | p, d)` read off the conditioned joints (`joint_s / sum_s joint_s`);
  * **for the discard**: r16 pricing its splits against each, on sampled deals -- how often the
    throw changes and what the change costs under the cut-mixed price.

Every value is the self-consistent one `exploitability` reads: settled, boundary re-solved against
the profile's reach, settled again.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.model import fitted  # noqa: E402
from version_6.src.rules import deck  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE, SEAT_SLOTS, slot_of  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.state.solver import SolverState  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('cut_heads', RUNS / 'cut-heads.py')
heads = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(heads)
say = heads.say


def _read(layout, flat, tab, prior, owner, rank):
    """`(value, V, joint)` for one rank's head in its own game (`None`: the blind control)."""
    sigma = np.load(heads.INTO / f'{heads._label(rank)}.npz')['sigma'].astype(np.float64)
    game = heads._game(layout, flat, tab, prior, rank)
    value = heads._cross(game, owner, sigma, sigma)
    pairs = game.pair_values(sigma=game.sigma, dtype=np.float64)
    return value, pairs, game.joint.copy(), 1.0 / game.scale


def _with_pairs(got, pairs, name):
    return fitted.Fitted(name, got.size, got.counts, got.sigma, pairs.astype(got.pairs.dtype),
                         got.axes, plies=got.plies, board=got.board, table=got.table,
                         rounds=got.rounds, steps=got.steps, swept=got.swept, spread=got.spread)


def _throws(got, blind, mixed, deals, seed, layout):
    """How often r16's throw moves when its pairs are the cut-mixed ones, and what that costs."""
    one = Solved(_with_pairs(got, blind, 'blind'), layout=layout)
    two = Solved(_with_pairs(got, mixed, 'mixed'), layout=layout)
    deck.seed(seed)
    moved = {PONE: 0, DEALER: 0}
    cost = {PONE: [], DEALER: []}
    for _ in range(deals):
        cards, _ = deck.deal(STANDARD)
        before = SolverState.at_discard(STANDARD, cards.pone, cards.dealer, (0, 0))
        for seat in SEAT_SLOTS:
            state = before.project(seat)
            a, b = one.throws(state), two.throws(state)
            slot = slot_of(seat)
            pick = max if slot == PONE else min
            first, second = pick(a, key=a.get), pick(b, key=b.get)
            if sorted(first) != sorted(second):
                moved[slot] += 1
            #: under the cut-mixed price, what keeping the blind choice gives up (pone-side)
            cost[slot].append(abs(b[second] - b[first]))
    return moved, {slot: np.array(cost[slot]) for slot in cost}


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--deals', type=int, default=4000)
    ask.add_argument('--seed', type=int, default=7)
    got = ask.parse_args()

    layout, flat, tab, model, prior = heads._built()
    owner = heads._owner(flat)
    value, blind, joint, mass = _read(layout, flat, tab, prior, owner, None)
    say(f'blind: value {value:+.5f}')
    values, masses, top, bottom = [], [], np.zeros_like(blind), np.zeros_like(blind)
    for rank in range(STANDARD.ranks):
        v, pairs, j, m = _read(layout, flat, tab, prior, owner, rank)
        values.append(v)
        masses.append(m)
        top += j * pairs
        bottom += j
        say(f'  {heads._label(rank)}: value {v:+.5f}, share {m:.5f}')
    share = np.array(masses) / sum(masses)
    average = float(share @ values)
    print(f'\ngame value: cut-mixed {average:+.5f} against blind {value:+.5f}, '
          f'difference {average - value:+.5f}', flush=True)
    print(f'  check: the conditioned masses sum to {sum(masses) / mass:.4f} times the blind one '
          f'(N - 8 = {STANDARD.ranks * STANDARD.suits - 2 * STANDARD.kept})', flush=True)

    mixed = np.where(bottom > 0.0, top / np.where(bottom > 0.0, bottom, 1.0), 0.0)
    weight = prior[PONE][:, None] * joint * prior[DEALER][None, :]
    weight = weight / weight.sum()
    gap = mixed - blind
    live = weight > 0.0
    print(f'per pair, weighted by deal: mean {float((weight * gap).sum()):+.5f}, mean |diff| '
          f'{float((weight * np.abs(gap)).sum()):.5f}, rms '
          f'{float(np.sqrt((weight * gap ** 2).sum())):.5f}, largest dealt '
          f'{float(np.abs(gap[live]).max()):.4f}', flush=True)
    for cut in (0.05, 0.1, 0.25):
        print(f'  deal mass with |diff| over {cut}: {float(weight[np.abs(gap) > cut].sum()):.2%}',
              flush=True)

    moved, cost = _throws(model, blind, mixed, got.deals, got.seed, layout)
    for slot, name in ((PONE, 'pone'), (DEALER, 'dealer')):
        print(f'discard, {name}: throw changes on {moved[slot] / got.deals:.2%} of {got.deals:,} '
              f'deals, costing {cost[slot].mean():.5f} a deal by the cut-mixed price '
              f'(largest {cost[slot].max():.3f})', flush=True)
    np.savez(heads.INTO / 'pairs.npz', blind=blind, mixed=mixed, weight=weight,
             values=np.array(values), share=share, blind_value=np.array(value))
    say('done')


if __name__ == '__main__':
    main()
