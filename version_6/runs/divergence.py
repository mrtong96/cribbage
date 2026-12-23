"""
Why a duel's decisive pairs were decisive: replayed, hand by hand, to where the two arms first part.

`pairs.play_pair` plays one deck twice with the deal swapped, and each chair gets the same random
stream in both arms. So hand k of the two games deals the same cards to the same chairs with the
other model in each, and the first decision where the two records differ is a position both models
faced exactly. Each hand is put in one class by that first difference:

  * **discard** -- a seat threw different cards. A throw is served at temperature 0, so this is a
    disagreement about the position and never a draw;
  * **play**, split three ways by the **overlap** of the two served mixtures at that position,
    `sum min(p, q)` over ranks -- the chance the two play alike under the best coupling:
    **draw** at `DRAW` or more, where the two mixtures are nearly one and the shared stream fell
    differently through them; **genuine** under `GENUINE`, where they want different cards; and
    **partial** between;
  * **same** -- no difference, up to suit in the play (the play reads no suit).

and its swing, the first model's net over the two arms (its points less the other's, summed), is
credited to that class. A hand played the same in both arms swings exactly 0.

Usage: divergence.py OBSERVATIONS.npz A.npz B.npz --pairs N --workers K --show M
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
from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.game import log  # noqa: E402
from version_6.src.game.log import Player  # noqa: E402
from version_6.src.ladder import pairs  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules import cards as C  # noqa: E402
from version_6.src.rules.seats import Seat, seating  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

DRAW, GENUINE = 0.8, 0.5
CLASSES = ('discard', 'play, genuine', 'play, partial', 'play, draw', 'same')
_BOTS = None


def _install(paths):
    global _BOTS
    layout = solver.Layout(S, window.PLIES)
    _BOTS = []
    for path in paths:
        got = fitted.load(path, S)
        _BOTS.append(Solved(got, layout=layout, name=got.name))


def _rank(card):
    return int(card) // S.suits


def _served(bot, seen):
    out = {}
    for card, w in bot.serve(bot.values(seen), seen).items():
        out[_rank(card)] = out.get(_rank(card), 0.0) + float(w)
    return out


def _nets(record):
    """
    Per hand, `{Player: points that hand}`, **uncapped**: the whole hand's pegging, shows, crib
    and heels, as if no game ended inside it. A capped score would credit a hand played alike in
    both arms with a swing whenever one arm reached the target inside it.
    """
    out = []
    for one, hand in log._walk(record):
        pegs = {Seat.PONE: 0, Seat.DEALER: 0}
        for seat, points, _ in hand.pegs:
            pegs[seat] += points
        shows = hand.shows()
        heels = sum(points for _, points, _ in hand.heels)
        roles = seating(one.dealing)
        out.append({roles[Seat.PONE]: pegs[Seat.PONE] + int(shows[0]),
                    roles[Seat.DEALER]: pegs[Seat.DEALER] + int(shows[1]) + int(shows[2]) + heels})
    return out


def _one(seed):
    a, b = _BOTS
    first, second = pairs.play_pair(a, b, S, seed)
    who = ({Player.FIRST: a, Player.SECOND: b}, {Player.FIRST: b, Player.SECOND: a})
    nets = (_nets(first), _nets(second))
    steps = (list(log.positions(first)), list(log.positions(second)))
    by_hand = [{}, {}]
    for arm in (0, 1):
        for p in steps[arm]:
            by_hand[arm].setdefault(p.hand, []).append(p)
    rows = []
    for k in range(min(first.length, second.length)):
        h1, h2 = first.hands[k], second.hands[k]
        if (h1.pone, h1.dealer, h1.starter) != (h2.pone, h2.dealer, h2.starter):
            raise RuntimeError(f'seed {seed} hand {k}: the two arms were not dealt alike')
        swing = 0.0
        for arm in (0, 1):
            mine = Player.FIRST if who[arm][Player.FIRST] is a else Player.SECOND
            swing += nets[arm][k][mine] - nets[arm][k][mine.other]
        kind, note = 'same', ''
        for p1, p2 in zip(by_hand[0][k], by_hand[1][k]):
            if isinstance(p1.chosen, tuple):
                if set(p1.chosen) != set(p2.chosen):
                    m1, m2 = who[0][p1.player], who[1][p2.player]
                    kind = 'discard'
                    note = (f'{p1.seen.seat.name.lower()} holding {C.show(sorted(p1.seen.kept), S)}:'
                            f' {m1.name} throws {C.show(sorted(p1.chosen), S)}, {m2.name} throws '
                            f'{C.show(sorted(p2.chosen), S)}')
                    break
                continue
            if _rank(p1.chosen) != _rank(p2.chosen):
                m1, m2 = who[0][p1.player], who[1][p2.player]
                s1, s2 = _served(m1, p1.seen), _served(m2, p2.seen)
                r1, r2 = _rank(p1.chosen), _rank(p2.chosen)
                overlap = sum(min(s1.get(r, 0.0), s2.get(r, 0.0)) for r in set(s1) | set(s2))
                kind = ('play, draw' if overlap >= DRAW else
                        'play, genuine' if overlap < GENUINE else 'play, partial')
                fmt = lambda s: ' '.join(f'{"A23456789TJQK"[r]}:{w:.2f}' for r, w in
                                         sorted(s.items(), key=lambda x: -x[1]) if w >= 0.005)
                note = (f'{p1.seen.seat.name.lower()} lay {len(p1.seen.gone) + 1}, overlap '
                        f'{overlap:.2f}: '
                        f'{m1.name} plays {"A23456789TJQK"[r1]} [{fmt(s1)}], '
                        f'{m2.name} plays {"A23456789TJQK"[r2]} [{fmt(s2)}]')
                break
        rows.append((seed, k, CLASSES.index(kind), swing, note))
    return rows


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument('observations')
    ask.add_argument('a')
    ask.add_argument('b')
    ask.add_argument('--pairs', type=int, default=300)
    ask.add_argument('--workers', type=int, default=3)
    ask.add_argument('--show', type=int, default=8, help='decisive pairs traced in full')
    ask.add_argument('--every', action='store_true',
                     help='take the first N pairs whatever they scored: a sample not '
                          'selected on its outcome, for what each class is worth')
    got = ask.parse_args()
    duel = pairs.load(got.observations, S)[0]
    scores = np.asarray(duel.scores)
    chosen = np.arange(len(scores)) if got.every else np.nonzero(scores != 0.5)[0]
    decisive = [duel.seed + int(i) for i in chosen[:got.pairs]]
    won = {duel.seed + int(i): float(scores[i]) for i in range(len(scores))}
    with mp.Pool(got.workers, initializer=_install, initargs=([got.a, got.b],)) as pool:
        done = pool.map(_one, decisive, chunksize=4)
    rows = [r for pair in done for r in pair]
    kinds = np.array([r[2] for r in rows])
    swing = np.array([r[3] for r in rows])
    sign = np.array([1.0 if won[r[0]] == 1.0 else -1.0 for r in rows])
    na = got.a.split('/')[-1].removesuffix('.npz')
    what = 'pairs, unselected,' if got.every else 'decisive pairs'
    print(f'{len(decisive)} {what} of {duel.pairs:,}, {len(rows):,} hands compared; swing is '
          f'{na}\'s net over both arms, uncapped; {na} won {sum(won[x] == 1.0 for x in decisive)}'
          f' and lost {sum(won[x] == 0.0 for x in decisive)} of these pairs')
    same = swing[kinds == CLASSES.index('same')]
    if same.size and np.abs(same).max() > 0:
        print(f'  CHECK FAILED: hands played alike swing up to {np.abs(same).max():.0f}')
    print(f'{"":>15} {"hands":>7} {"share":>6} {"swing a hand":>18} {"swing total":>12} '
          f'{"toward pair winner":>19}')
    for i, name in enumerate(CLASSES):
        m = kinds == i
        se = swing[m].std(ddof=1) / np.sqrt(m.sum()) if m.sum() > 1 else 0.0
        print(f'{name:>15} {m.sum():>7,} {m.mean():>6.1%} '
              f'{swing[m].mean() if m.any() else 0:>+8.3f}+/-{se:.3f} '
              f'{swing[m].sum():>+12.0f} {(swing[m] * sign[m]).sum():>+19.0f}')
    print('\n"toward pair winner" sums each hand\'s swing toward whichever model won that pair')
    for seed in decisive[:got.show]:
        print(f'\npair {seed}: {na} {"won both" if won[seed] == 1.0 else "lost both"}')
        for r in (r for r in rows if r[0] == seed and r[2] != CLASSES.index('same')):
            print(f'  hand {r[1] + 1:>2} {CLASSES[r[2]]:>13}, swing {r[3]:+4.0f}: {r[4]}')


if __name__ == '__main__':
    main()
