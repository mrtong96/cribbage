"""
How far r16's head is from equilibrium, position by position (DESIGN.md §4.6b).

For every node of the window and every holding of the seat to act, the **local gap**: how much the
best card's counterfactual value beats the head's own mixture, in the solve's own game, per unit of
the opponent's reach -- points a hand, the number a user's note found at 0.72 against the mixture
(0.95 against the alternatives) for the dealer holding 4-J-Q after A-J-A.

One CFR backward pass with learning on, into scratch regret and sum arrays: `cfr.backward`'s regret
update is exactly `flip * (value(action) - value(mixture))` per row and action, so the largest per
row is the gap. Read self-consistently, as `exploitability` reads a profile: settled, the boundary
re-solved against the profile's reach, settled again.

Weighted two ways, because they answer different questions: by how often play reaches the decision
(the mover's own reach times the opponent's), which is what a game meets; and unweighted over every
decision play can reach at all, which is what a learner wandering off the line meets.

That product is also what the review's confidence tiers read (`Solved.line`), and the tables by it
are where `review.CONFIDENT` and `UNTRAINED` come from.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit import cfr  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver, window  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
_began = time.perf_counter()


def say(line):
    print(f'{line}   {time.perf_counter() - _began:.0f}s', flush=True)


def wquantile(x, w, q):
    order = np.argsort(x)
    cum = np.cumsum(w[order])
    return float(x[order][np.searchsorted(cum, q * cum[-1])])


def main():
    got = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    layout = solver.Layout(S, window.PLIES)
    flat = solver.Flat(layout)
    tab = boundary.Tabulated(layout, removal=True)
    prior = alternate.priors_of({s: got.tables[s].keeps for s in (PONE, DEALER)}, flat.root_class)
    game = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tab)
    sigma = np.asarray(got.sigma, dtype=np.float64)
    game._settle(sigma)
    tab.resolve(game.reach, game.leafv, scale=game.scale)
    game._settle(sigma)
    say('settled, self-consistent')
    regret = np.zeros(flat.act_total)
    scratch = np.zeros(flat.act_total)
    cfr.backward(*game._structure(), flat.leaf_at, game.leafv, game.reach, game.value, regret,
                 scratch, game.buf_m, game.buf_t, game.each, True)
    say('one learning pass into scratch arrays')

    gaps, weights, owns, depths, opps = [], [], [], [], []
    for at, node in enumerate(layout.nodes):
        if node.leaf or not node.acts:
            continue
        mover, other = node.turn, 1 - node.turn
        wide, cols = int(layout.width[at, mover]), int(layout.act_n[at])
        base = int(flat.reg_at[at])
        block = regret[base:base + wide * cols].reshape(wide, cols)
        legal = flat.steps[base:base + wide * cols].reshape(wide, cols) >= 0
        opp = game.reach[other, int(flat.off[at, other]):int(flat.off[at, other])
                         + int(flat.wid[at, other])].sum()
        own = game.reach[mover, int(flat.off[at, mover]):int(flat.off[at, mover]) + wide]
        if opp <= 0.0:
            continue
        best = np.where(legal, block, -np.inf).max(axis=1)
        live = (legal.sum(axis=1) > 1) & (own > 0.0) & np.isfinite(best)
        gaps.append(np.maximum(best[live], 0.0) / opp)
        weights.append(own[live] * opp)
        owns.append(own[live])
        opps.append(np.full(int(live.sum()), opp))
        depths.append(np.full(int(live.sum()), len(node.laid[PONE]) + len(node.laid[DEALER])))
    gap, weight = np.concatenate(gaps), np.concatenate(weights)
    own, opp, depth = np.concatenate(owns), np.concatenate(opps), np.concatenate(depths)
    say(f'{gap.size:,} reachable decisions with a choice (holding x position)')

    print('\nlocal gap, points a hand against the head\'s own mixture:')
    print(f'  {"":<34}{"by how often reached":>22}{"every decision alike":>22}')
    for q in (0.5, 0.9, 0.99, 0.999):
        print(f'  {f"{q:.1%} quantile":<34}{wquantile(gap, weight, q):>22.4f}'
              f'{float(np.quantile(gap, q)):>22.4f}')
    for cut in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        print(f'  {f"share over {cut}":<34}{weight[gap > cut].sum() / weight.sum():>22.2%}'
              f'{(gap > cut).mean():>22.2%}')
    print(f'  {"mean":<34}{(gap * weight).sum() / weight.sum():>22.4f}{gap.mean():>22.4f}')

    print('\nby the mover\'s own reach (how likely the model was to be holding this here):')
    edges = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        pick = (own > lo) & (own <= hi)
        if pick.any():
            share = weight[pick].sum() / weight.sum()
            print(f'  own reach ({lo:.0e}, {hi:.0e}]: {pick.mean():6.1%} of decisions, '
                  f'{share:7.3%} of play; mean gap {gap[pick].mean():.4f}, '
                  f'90% {np.quantile(gap[pick], 0.9):.4f}, '
                  f'over 0.25 {(gap[pick] > 0.25).mean():.1%}')

    print('\nby how often play reaches it (own reach x the opponent\'s, `Solved.line`):')
    edges = [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 1e-3, 1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        pick = (weight > lo) & (weight <= hi)
        if pick.any():
            share = weight[pick].sum() / weight.sum()
            print(f'  reached ({lo:.0e}, {hi:.0e}]: {pick.mean():6.1%} of decisions, '
                  f'{share:7.3%} of play; mean gap {gap[pick].mean():.4f}, '
                  f'90% {np.quantile(gap[pick], 0.9):.4f}, '
                  f'over 0.25 {(gap[pick] > 0.25).mean():.1%}')

    print('\nthe review\'s tiers (`review.CONFIDENT`, `UNTRAINED`), against own reach\'s old ones:')
    for name, by, high, low in (('combined', weight, 1e-6, 1e-7), ('own reach', own, 1e-4, 1e-5)):
        for tier, pick in (('standard', by >= high), ('low confidence', (by >= low) & (by < high)),
                           ('unreliable', by < low)):
            share = weight[pick].sum() / weight.sum()
            print(f'  {name:<10}{tier:<16}{pick.mean():6.1%} of decisions, {share:7.3%} of play; '
                  f'mean gap {gap[pick].mean():.4f}, 90% {np.quantile(gap[pick], 0.9):.4f}, '
                  f'over 0.25 {(gap[pick] > 0.25).mean():.1%}')

    print('\nby depth (cards already laid):')
    for d in range(5):
        pick = depth == d
        if pick.any():
            share = weight[pick].sum() / weight.sum()
            mean = (gap[pick] * weight[pick]).sum() / weight[pick].sum()
            print(f'  {d} laid: {pick.mean():6.1%} of decisions, {share:6.2%} of play; '
                  f'reach-weighted mean {mean:.4f}, unweighted mean {gap[pick].mean():.4f}')
    np.savez_compressed(RUNS / 'node-gaps.npz', gap=gap, weight=weight, own=own, opp=opp, depth=depth)
    say('rows -> runs/node-gaps.npz')


if __name__ == '__main__':
    main()
