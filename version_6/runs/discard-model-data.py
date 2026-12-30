"""
Training data for the discard pilot (DESIGN.md §4.6b): can a learned model of the board models'
discards, plus the exceptions it leaves, store them in less than a table of decisions?

The same sampled hands at every settled board. Per hand: each of its 15 splits' features, which
split the board chose, and the board's own value for every split (so a model's miss can be priced
as regret rather than only counted). Features need nothing trained at a board:

  * board-free numbers (`discard.terms_for` on r16): the EV model's pegging differential and its
    value of the split, the show's minimum, mean and chance of reaching 1..8, the crib's minimum
    and mean, the opponent's expected show;
  * the cards: kept ranks as counts, the four kept values sorted, fives, tens, low cards (A-4),
    pairs, the longest run, fifteens inside the keep, a jack, a four-flush; the two thrown ranks,
    a thrown pair, a thrown five, a thrown fifteen;
  * the board: the seat, what each seat still needs.

    python version_6/runs/discard-model-data.py > version_6/runs/discard-model-data.log
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMBA_NUM_THREADS')})

import itertools  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit.cards import rank_of, suit_of  # noqa: E402
from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import discard, fitted  # noqa: E402
from version_6.src.rules import deck  # noqa: E402
from version_6.src.rules.seats import PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
OUT = RUNS / 'discard-model'
BOARDS = {(120, 120): 5, (119, 120): 5, (120, 119): 5, (118, 120): 4, (119, 119): 5}
HANDS = 5000

NAMES = (['peg', 'ev', 'show_min', 'show_mean'] + [f'show_ge{k}' for k in range(1, 9)]
         + ['crib_min', 'crib_mean', 'their_show']
         + [f'keep_r{r}' for r in range(13)] + [f'keep_v{i}' for i in range(4)]
         + ['fives', 'tens', 'lows', 'pairs', 'run', 'fifteens', 'jack', 'flush4']
         + ['throw_v0', 'throw_v1', 'throw_r0', 'throw_r1', 'throw_pair', 'throw_five',
            'throw_fifteen', 'seat', 'need_me', 'need_them'])

_SHARED = None


def path_of(board):
    name = f'standard-removal-b{board[0]}-{board[1]}-r{BOARDS[board]:02d}.npz'
    return RUNS / 'boards-removal' / name


def cards_features(keep, throw):
    ranks = sorted(int(rank_of(c, S.suits)) for c in keep)
    values = [min(r + 1, 10) for r in ranks]
    counts = np.bincount(ranks, minlength=13)
    run, best = 1, 1
    present = sorted(set(ranks))
    for a, b in zip(present, present[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    fifteens = sum(1 for n in range(2, 5) for combo in itertools.combinations(values, n)
                   if sum(combo) == 15)
    suits = [int(suit_of(c, S.suits)) for c in keep]
    tr = sorted(int(rank_of(c, S.suits)) for c in throw)
    tv = [min(r + 1, 10) for r in tr]
    return (list(counts) + values
            + [counts[4], sum(v == 10 for v in values), sum(r <= 3 for r in ranks),
               int((counts * (counts - 1) // 2).sum()), best if len(present) > 1 else 1, fifteens,
               int(counts[10] > 0), int(len(set(suits)) == 1)]
            + tv + tr + [int(tr[0] == tr[1]), int(4 in tr), int(sum(tv) == 15)])


def _install():
    global _SHARED
    held = np.load(RUNS / 'wblind-standard-removal-r16.npz')
    drawn = lattice.Outcomes(S, held['joint'], held['first'], int(held['hands']))
    absolute = lattice.objective(lattice.solved(drawn, drawn), S)
    was = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    deck.seed(29)
    deals = [deck.deal(S)[0] for _ in range(HANDS)]
    _SHARED = (absolute, was, deals)


def _board(board):
    absolute, was, deals = _SHARED
    room = discard.counting_room(S)
    mine = fitted.load(str(path_of(board)), S, board=board, table=absolute)
    began = time.perf_counter()
    feats = np.zeros((2, HANDS, 15, len(NAMES)), dtype=np.float32)
    values = np.zeros((2, HANDS, 15))
    chosen = np.zeros((2, HANDS), dtype=np.int64)
    for seat in (0, 1):
        need_me, need_them = S.target - board[seat], S.target - board[1 - seat]
        for h, deal in enumerate(deals):
            hand = deal.pone if seat == PONE else deal.dealer
            terms = discard.terms_for(S, hand, seat, was.pairs, was.axes, room=room,
                                      tables=was.tables[1 - seat])
            ev = discard.value_of(terms, seat)
            worth = discard.split_values(S, hand, seat, mine.pairs, mine.axes, room=room,
                                         tables=mine.tables[1 - seat], spread=mine.spread,
                                         table=mine.table, board=board)
            for s, (one, e) in enumerate(zip(terms, ev)):
                show, crib = np.asarray(one.own_show), np.asarray(one.crib)
                pts = np.arange(show.shape[0])
                reach = np.cumsum(show[::-1])[::-1]
                feats[seat, h, s] = ([one.pegging, e, np.flatnonzero(show)[0], show @ pts]
                                     + [reach[k] for k in range(1, 9)]
                                     + [np.flatnonzero(crib)[0], crib @ pts[:crib.shape[0]],
                                        np.asarray(one.their_show) @ np.arange(
                                            len(one.their_show))]
                                     + cards_features(one.keep, one.throw)
                                     + [seat, need_me, need_them])
                values[seat, h, s] = worth[(one.keep, one.throw)]
            chosen[seat, h] = int(np.argmax(values[seat, h]))
    np.savez_compressed(OUT / f'b{board[0]}-{board[1]}.npz', feats=feats, values=values,
                        chosen=chosen, names=np.array(NAMES), board=np.array(board))
    return board, time.perf_counter() - began


def main():
    OUT.mkdir(exist_ok=True)
    began = time.perf_counter()
    with mp.get_context('fork').Pool(len(BOARDS), initializer=_install) as pool:
        for board, spent in pool.imap_unordered(_board, list(BOARDS)):
            print(f'{board[0]}-{board[1]}: {2 * HANDS} hands in {spent / 60:.1f} min', flush=True)
    print(f'{len(NAMES)} features a split; done in {(time.perf_counter() - began) / 60:.1f} min')


if __name__ == '__main__':
    main()
