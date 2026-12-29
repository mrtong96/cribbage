"""
Re-solving the window from a rarely visited position: a prototype, timed (DESIGN.md §4.6b).

After a human blunder the bot meets window nodes its own solve barely visited, where the head's
average strategy is untrained. This re-solves the rest of the window from such a node: a CFR over
the node's subtree only, both seats' holdings as distributions at that node, the leaves valued by
the exact tail (`boundary.values_at`), conditioned once on the solved reach and solved again, as
the alternation conditions its leaves. It reports, by cards already laid, what that costs and what
it buys.

**The two ranges at the node.** The human's: uniform over every holding consistent with what the
bot can see -- the deck prior, since the human has left the model's lines and its posterior is
built on a model the human is not following. The bot's: the model's own posterior over the bot's
holding as the human would compute it (`Solved._mass` from the human's seat), since the bot has
been playing its mixture.

**What is measured.** For each position: the subtree's nodes, cells and leaves; seconds for the
leaf values and per iteration; the subgame exploitability (both seats best-responding) after 50,
100, 200 and 400 iterations, and the blueprint head's on the same subgame; and the bot's own
holding's value under a best-responding human, blueprint against re-solved -- the local gain.

Positions come from self-play with a blunder injected: one seat lays a uniformly random legal card
at ply one or two, and the other seat's later window decisions are re-solved.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import collections  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.resolving import Subgame, blueprint  # noqa: E402
from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.jit import indexing  # noqa: E402
from version_6.src.model import belief, boundary, fitted, solver, window  # noqa: E402
from version_6.src.rules import deck  # noqa: E402
from version_6.src.rules.hand import Hand  # noqa: E402
from version_6.src.rules.seats import PONE, SEAT_SLOTS, slot_of  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402
from version_6.src.state.solver import SolverState  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
CHECKPOINTS = (50, 100, 200, 400)
_began = time.perf_counter()


def say(line):
    print(f'{line}   {time.perf_counter() - _began:.0f}s', flush=True)


def ranges(bot, layout, at, state_bot, state_human):
    """Both seats' distributions over the node's compacted classes: deck for the human, the
    model's posterior for the bot (as the human would compute it)."""
    size = layout.size
    out = [None, None]
    me, them = slot_of(state_bot.seat), slot_of(state_human.seat)
    #: the human: uniform over holdings consistent with what the bot sees
    human = np.zeros(layout.width[at, them])
    for cards, weight in belief.deck(state_bot, state_bot.opponent_cards).folded(size).items():
        row = layout.place[at][them][indexing.index_of(size, indexing.PEGGING, cards)]
        if row >= 0:
            human[row] += weight
    #: the bot: the model's posterior over its rest, from the human's seat
    mine = np.zeros(layout.width[at, me])
    for ranks, weight in bot._mass(state_human).items():
        cards = belief._standing_for(ranks, (), size)
        if cards is None:
            continue
        row = layout.place[at][me][indexing.index_of(size, indexing.PEGGING, cards)]
        if row >= 0:
            mine[row] += weight
    out[them], out[me] = human, mine
    for seat in (0, 1):
        total = out[seat].sum()
        if total <= 0:
            return None
        out[seat] = out[seat] / total
    return out


def positions(bot, hands, seed):
    """Window decisions met after an injected blunder: (state for the decider, state for the
    other seat, cards laid). One seat lays a random legal card at ply one or two."""
    deck.seed(seed)
    rng = np.random.default_rng(seed)
    for _ in range(hands):
        cards, starter = deck.deal(S)
        hand = Hand(cards, S, board=(0, 0))
        before = SolverState.at_discard(S, cards.pone, cards.dealer, (0, 0))
        thrown = tuple(tuple(int(c) for c in bot.choose(before.project(seat))) for seat in SEAT_SLOTS)
        for seat in SEAT_SLOTS:
            hand.discard(seat, thrown[slot_of(seat)])
        hand.turn_starter(starter)
        kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)
        blunder_at = int(rng.integers(0, 2))
        blunderer = None
        while not hand.play.spent:
            seat = hand.play.turn
            whole = SolverState.of(hand.play, kept, thrown, starter, (0, 0))
            state = whole.project(seat)
            laid = len(state.public)
            if laid == blunder_at and blunderer is None:
                blunderer = seat
                legal = state.legal()
                card = int(legal[int(rng.integers(len(legal)))])
            else:
                if blunderer is not None and seat is not blunderer and 2 <= laid <= 4 \
                        and len({c // 4 for c in state.legal()}) > 1:
                    yield state, whole.project(seat.other), laid
                card = int(bot.choose(state))
            hand.lay(card)


def main():
    got = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    layout = solver.Layout(S, window.PLIES)
    bot = Solved(got, layout=layout)
    room = boundary.room_for(S)
    say('loaded')
    rows = []
    hands = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    for state, other, laid in positions(bot, hands, seed=4242):
        at = window.locate(layout.nodes, layout.root, state.public, slot_of(state.seat), state.total)
        if at == window.BEYOND or layout.nodes[at].leaf:
            continue
        line = bot.line(state)
        prior = ranges(bot, layout, at, state, other)
        if prior is None:
            continue
        sub = Subgame(layout, at, prior)
        sizes = sub.counts()
        t = time.perf_counter()
        sub.value_leaves(room)
        leaf_s = time.perf_counter() - t
        base = blueprint(sub, got)
        blue_gap = sub.exploitability(base)
        gaps, done, iter_s = {}, 0, 0.0
        for stop in CHECKPOINTS:
            t = time.perf_counter()
            while done < stop:
                sub.iterate()
                done += 1
            iter_s += time.perf_counter() - t
            gaps[stop] = sub.exploitability({a: sub.strategy(a, True) for a in sub.steps})
            if stop == CHECKPOINTS[1]:
                #: the leaves conditioned on the solved reach, once, as the alternation does
                t = time.perf_counter()
                sub.value_leaves(room, sub.reach)
                leaf_s += time.perf_counter() - t
        resolved = {a: sub.strategy(a, True) for a in sub.steps}
        me = slot_of(state.seat)
        row = int(layout.place[at][me][indexing.index_of(S, indexing.PEGGING, tuple(state.held))])
        rows.append({'laid': laid, 'line': line, **sizes, 'leaf_s': leaf_s,
                     'iter_ms': 1000 * iter_s / CHECKPOINTS[-1],
                     'gap_blueprint': blue_gap, **{f'gap_{k}': v for k, v in gaps.items()},
                     'gain': None if row < 0 else
                     own_value(sub, at, me, row, resolved) - own_value(sub, at, me, row, base)})
        r = rows[-1]
        say(f'{laid} laid, line {line:.1e}: {sizes["nodes"]} nodes, {sizes["cells"]:,} cells, '
            f'{sizes["leaves"]} leaves; leaves {leaf_s:.2f}s, {r["iter_ms"]:.1f} ms/iter; '
            f'gap blueprint {blue_gap:.3f} -> {gaps[50]:.3f}/{gaps[100]:.3f}/{gaps[200]:.3f}/'
            f'{gaps[400]:.3f}; own hand gains {r["gain"]}')
    (RUNS / 'resolve-proto.json').write_text(json.dumps(rows, indent=1))
    by = collections.defaultdict(list)
    for r in rows:
        by[r['laid']].append(r)
    print('\nby cards laid (medians):')
    for laid in sorted(by):
        some = by[laid]
        med = lambda k: float(np.median([r[k] for r in some if r[k] is not None]))  # noqa: E731
        print(f'  {laid} laid, {len(some)} positions: {med("nodes"):.0f} nodes, '
              f'{med("cells"):,.0f} cells; leaves {med("leaf_s"):.2f}s, {med("iter_ms"):.1f} ms/iter; '
              f'gap blueprint '
              f'{med("gap_blueprint"):.3f}, re-solved {med("gap_100"):.3f} at 100, '
              f'{med("gap_400"):.3f} at 400; own-hand gain {med("gain"):+.3f}')


def own_value(sub, at, me, row, strategies):
    """
    The bot's actual holding's value at the node, to the bot, with the human best-responding to
    `strategies`. The human's range is normalised, so a class's counterfactual value is its value.
    """
    sub.best_response(strategies, 1 - me)
    sign = 1.0 if me == PONE else -1.0
    return sign * float(sub.value[(at, me)][row])


if __name__ == '__main__':
    main()
