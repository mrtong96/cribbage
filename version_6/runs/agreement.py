"""
How often two fitted models agree, at the discard and in the play, on situations real play reaches.

**Discard:** each model prices the fifteen throws and serves the best one (temperature 0), so the
measure is plain agreement -- the share of deals where the two throw the same two cards -- and,
where they differ, what the other's throw costs under each model's own prices.

**Play:** inside the window a seat serves the head's mixture, so agreement is the **overlap**
`sum_a min(p_a, q_a)` = 1 - total variation: the chance the two play the same card under the
coupling that lines their mixtures up best. Compared by rank, because the play reads no suit.
Past the window both serve an argmax and the overlap is 0 or 1. Also reported: `sum_a p_a q_a`,
the chance two independent draws coincide, which a mixed seat cannot score 1 on even against
itself.

States come from games driven by each model on alternate deals, so neither model's habits pick
the situations alone. Usage: agreement.py A.npz B.npz --deals N --workers K
"""
import os
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, '/Users/mtong/src/cribbage')
from version_6.src.bot.serving import Mixture  # noqa: E402
from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules.hand import Deal, Hand  # noqa: E402
from version_6.src.rules.seats import Seat  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402
from version_6.src.state.solver import SolverState  # noqa: E402

SEATS = (Seat.PONE, Seat.DEALER)
_BOTS = None


def _install(paths):
    global _BOTS
    layout = solver.Layout(S, window.PLIES)
    _BOTS = []
    for path in paths:
        got = fitted.load(path, S)
        _BOTS.append(Solved(got, layout=layout, name=got.name))


def _by_rank(served):
    out = {}
    for card, weight in served.items():
        out[int(card) // S.suits] = out.get(int(card) // S.suits, 0.0) + float(weight)
    return out


def _one(seed):
    """Discard rows `(seat, agree, cost under A, cost under B)`; play rows `(ply, mixed, overlap,
    coincide)` -- `mixed` is whether either model published a mixture there."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(S.deck)
    pone, dealer = tuple(int(c) for c in order[:6]), tuple(int(c) for c in order[6:12])
    starter = int(order[12])
    a, b = _BOTS
    drive = _BOTS[seed % 2]
    for bot in _BOTS:
        bot.reseed(seed)
    before = SolverState.at_discard(S, pone, dealer)
    discards, throws = [], {}
    for seat in SEATS:
        seen = before.project(seat)
        va, vb = a.values(seen), b.values(seen)
        sign = 1.0 if seat is Seat.PONE else -1.0
        ta, tb = max(va, key=lambda t: sign * va[t]), max(vb, key=lambda t: sign * vb[t])
        same = set(ta) == set(tb)
        discards.append((int(seat is Seat.DEALER), same, sign * (va[ta] - va[tb]),
                         sign * (vb[tb] - vb[ta])))
        throws[seat] = tuple(int(c) for c in (ta if drive is a else tb))
    hand = Hand(Deal(pone, dealer), S)
    for seat in SEATS:
        hand.discard(seat, throws[seat])
    hand.turn_starter(starter)
    kept = (hand.kept(Seat.PONE), hand.kept(Seat.DEALER))
    order_thrown = (throws[Seat.PONE], throws[Seat.DEALER])
    plays, ply = [], 0
    while not hand.play.spent:
        seen = SolverState.of(hand.play, kept, order_thrown, starter, (0, 0)) \
            .project(hand.play.turn)
        pa, pb = a.values(seen), b.values(seen)
        mixed = isinstance(pa, Mixture) or isinstance(pb, Mixture)
        sa, sb = _by_rank(a.serve(pa, seen)), _by_rank(b.serve(pb, seen))
        ranks = set(sa) | set(sb)
        overlap = sum(min(sa.get(r, 0.0), sb.get(r, 0.0)) for r in ranks)
        coincide = sum(sa.get(r, 0.0) * sb.get(r, 0.0) for r in ranks)
        if len(ranks) > 1 or len(seen.legal()) > 1:
            plays.append((ply, mixed, overlap, coincide))
        card = drive.serve(pa if drive is a else pb, seen)
        cards = tuple(card)
        running = np.cumsum([card[c] for c in cards])
        hand.lay(int(cards[int(np.searchsorted(running, rng.random() * running[-1]))]))
        ply += 1
    return discards, plays


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument('a')
    ask.add_argument('b')
    ask.add_argument('--deals', type=int, default=4000)
    ask.add_argument('--workers', type=int, default=3)
    got = ask.parse_args()
    with mp.Pool(got.workers, initializer=_install, initargs=([got.a, got.b],)) as pool:
        done = pool.map(_one, range(got.deals), chunksize=25)
    disc = np.array([row for d, _ in done for row in d], dtype=np.float64)
    play = np.array([row for _, p in done for row in p], dtype=np.float64)
    na, nb = (p.split('/')[-1].removesuffix('.npz') for p in (got.a, got.b))
    print(f'{na} (A) against {nb} (B), {got.deals:,} deals, driven by each on alternate deals')
    print('\ndiscard (both serve their best-priced throw)')
    for slot, seat in enumerate(('pone', 'dealer')):
        rows = disc[disc[:, 0] == slot]
        agree = rows[:, 1].mean()
        off = rows[rows[:, 1] == 0]
        se = np.sqrt(agree * (1 - agree) / len(rows))
        print(f'  {seat:>6}: same throw {agree:.1%} +/- {se:.1%} of {len(rows):,} deals; '
              f'where they differ, B\'s throw costs {off[:, 2].mean() if len(off) else 0:.3f} '
              f'under A\'s prices, A\'s costs {off[:, 3].mean() if len(off) else 0:.3f} under '
              f'B\'s; per deal {rows[:, 2].mean():.4f} / {rows[:, 3].mean():.4f}')
    print('\nplay, decisions with a real choice (overlap = 1 - total variation, by rank)')
    for label, keep in (('inside the window (plies 1-5)', play[:, 0] < 5),
                        ('past the window (plies 6-8)', play[:, 0] >= 5),
                        ('every decision', np.ones(len(play), bool))):
        rows = play[keep]
        if not len(rows):
            continue
        print(f'  {label:>30}: overlap {rows[:, 2].mean():.3f}, two draws coincide '
              f'{rows[:, 3].mean():.3f}, mixed at {rows[:, 1].mean():.0%} of {len(rows):,} '
              f'decisions; overlap under 0.5 at {(rows[:, 2] < 0.5).mean():.1%}')
    for ply in range(8):
        rows = play[play[:, 0] == ply]
        if len(rows):
            print(f'    ply {ply + 1}: overlap {rows[:, 2].mean():.3f} over {len(rows):,}')


if __name__ == '__main__':
    main()
