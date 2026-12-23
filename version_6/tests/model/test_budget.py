"""
What the discard's approximations cost, as a number that can regress (DESIGN.md §4.3e, §4.3f).

Every other test of these terms pins an **ordering** -- the factorised belief beats the lift beats
chance, the repaired starter pool beats the raw one, the correction lifts the estimate. Those fail
on a sign flip or a wiring break and pass on an error that has doubled, which is the regression
most likely to happen and the one nobody would notice.

So the terms are measured instead, against the game rather than against each other:

  * **sampled at `STANDARD`**, not enumerated at a reduced size. `CRAMPED` exaggerates the starter
    pool about a hundredfold -- two starters of eight against two of forty-two -- so a budget
    measured there would be a budget for a game nobody plays (§4.3e);
  * **reach-weighted**, which the sampling does rather than the arithmetic: hero hands are drawn
    from the deck's own deal distribution, so a plain mean over the sample weights each state by
    how often the game arrives at it, and an error at a state nobody reaches costs what it should;
  * **as an RMS**, so that half a point high on one hand and half a point low on the next does not
    average to "accurate";
  * **with the reference's own noise subtracted** (`oracle.score.Budget`), because the sampled
    truth's standard error here is larger than the term being measured and a raw figure would
    mostly report how many draws were taken.

**Each term is measured twice, against one set of samples.** An absolute ceiling alone is
brittle from both sides: loose enough to be safe and it misses a correction that stopped working,
tight enough to catch that and a legitimate change trips it. So the same sampled truth also prices
the term with its correction **switched off**, and the test asserts both -- the error is under a
ceiling, and it is meaningfully below what the uncorrected term would cost. The second is
self-calibrating, so it survives the figures moving; the first catches both halves drifting
together, which the second cannot see. Sampling the truth is what costs, and it is paid once.

**The ceilings are regression guards and not accuracy claims.** §7 says every one of these figures
moves when a real policy replaces §4.2's placeholder, so a budget pinned to today's value would
fail at M14 for the right reason and be edited away. They sit at about twice what is measured, and
`Budget.under` tests the *lower* end of the interval -- a sample too small to resolve the error
reports agreement, because a budget should fail when the error grew and not when the measurement
was cheap.
"""
import numpy as np
import pytest

from version_6.src.jit import show as kernel
from version_6.src.model import discard
from version_6.src.oracle import score
from version_6.src.rules.cards import deck_of
from version_6.src.rules.size import STANDARD as S

#: fixed so the budget is a measurement and not a lottery; the ceilings carry the headroom
SEED, HANDS, DRAWS, SWEEP = 11, 50, 1500, 20_000

POINTS = np.arange(discard.CRIB_SLOTS, dtype=np.float64)


@pytest.fixture(scope='module')
def swept():
    """The placeholder policy's tables, and a sample of hero hands drawn from the deal."""
    rng = np.random.default_rng(SEED)
    deck = list(deck_of(S))
    room = discard.counting_room(S)
    pick = discard.best_show_keeper(S, room)
    tables = discard.sweep_tables(S, pick, room, [
        tuple(sorted(int(c) for c in rng.choice(deck, S.dealt, replace=False)))
        for _ in range(SWEEP)])
    hands = [tuple(sorted(int(c) for c in rng.choice(deck, S.dealt, replace=False)))
             for _ in range(HANDS)]
    #: the sampler is **not** handed back. Both tests draw from a stream of their own, so running
    #: one alone and running both give the same numbers -- a budget whose value depends on what
    #: else ran is a budget nobody can reproduce from a failure message
    return pick, room, tables, hands


def opponent_sixes(hero, pick, rng, draws):
    """`draws` opponent sixes, with what each keeps. The hero's six is what they cannot hold."""
    pool = np.array([c for c in deck_of(S) if c not in set(hero)], dtype=np.int64)
    for _ in range(draws):
        six = tuple(sorted(int(c) for c in rng.choice(pool, S.dealt, replace=False)))
        yield six, pick(six)


def test_the_opponent_s_show_stays_inside_its_budget(swept):
    """
    §4.3e's term: the suit conditional, the class representative, and the starter pool repair.

    **The starter is averaged exactly and only the opponent's six is sampled**, because the six is
    the axis the model approximates and the starter is one it computes. Sampling both would spend
    the draws measuring something already known to be right.

    What this would catch that the ordering tests cannot: a suit conditional that silently stopped
    being conditioned, a class representative taken from the wrong rung, a starter pool repair
    applied with the wrong sign at a size where the direction still happens to hold.
    """
    pick, room, tables, hands = swept
    rng = np.random.default_rng(SEED + 1)
    rules, counts, ranks, row, _ = room
    #: the same tables with nothing thrown back into the starter pool, which is §4.3e's defect
    #: as it stood before the repair. Priced from the same samples, so it is nearly free
    bare = discard.PolicyTables(S, tables.cond, np.zeros_like(tables.tossed), tables.reps,
                                tables.pair, tables.kept, tables.keeps, tables.from_six)
    rows, without = [], []
    for hero in hands:
        belief = discard.keep_belief(S, hero, tables=tables)
        model = discard.opponent_show(S, hero, tables, belief)
        plain = discard.opponent_show(S, hero, bare, belief)
        seen = np.empty(DRAWS)
        for at, (six, kept) in enumerate(opponent_sixes(hero, pick, rng, DRAWS)):
            gone = set(six) | set(hero)
            kernel.against_every_starter(np.asarray(kept, dtype=np.int64), S.kept,
                                         rules, counts, ranks, False, row)
            seen[at] = np.mean([row[c] for c in range(S.deck) if c not in gone])
        rows.append((model, seen.mean(), seen.var(ddof=1), DRAWS))
        without.append((plain, seen.mean(), seen.var(ddof=1), DRAWS))

    got, raw = score.budget_of(rows), score.budget_of(without)
    assert got.n == HANDS
    assert got.under(0.25), f'the opponent show term has grown: {got}'
    assert got.rms < 0.8 * raw.rms, \
        f'the starter pool repair stopped paying for itself: {got} against {raw}'


def test_the_crib_stays_inside_its_budget(swept):
    """
    §4.3f's term: the throw table, its first-order reweight, and the cut odds against `kept`.

    version_5 §10.1 priced the two corrections this term carries at 0.186 and 0.522 rating points,
    against 0.008 for the show's suit conditional -- so this is where the discard's accuracy lives,
    and it is the one that moves which split wins rather than shifting all fifteen alike.
    """
    pick, room, tables, hands = swept
    rng = np.random.default_rng(SEED + 2)
    rules, counts, ranks, _, five = room
    rows, without = [], []
    for hero in hands:
        _, throw = discard.splits(hero, S)[0]
        model = float(discard.crib_spread(S, throw, hero, room, tables) @ POINTS)
        #: §4.3f's two defects together: the opponent's throw taken uniformly over every pair,
        #: and their four kept cards left in the starter pool. `tables` of `None` is both
        plain = float(discard.crib_spread(S, throw, hero, room, None) @ POINTS)
        seen = np.empty(DRAWS)
        for at, (six, kept) in enumerate(opponent_sixes(hero, pick, rng, DRAWS)):
            held = set(kept)
            loose = sorted(c for c in six if c not in held)
            gone = set(six) | set(hero)
            five[0], five[1], five[2], five[3] = throw[0], throw[1], loose[0], loose[1]
            total = n = 0
            for cut in range(S.deck):
                if cut not in gone:
                    total += kernel.score(five, 4, cut, rules, counts, ranks, True)
                    n += 1
            seen[at] = total / n
        rows.append((model, seen.mean(), seen.var(ddof=1), DRAWS))
        without.append((plain, seen.mean(), seen.var(ddof=1), DRAWS))

    got, raw = score.budget_of(rows), score.budget_of(without)
    assert got.n == HANDS
    assert got.under(0.20), f'the crib term has grown: {got}'
    assert got.rms < 0.8 * raw.rms, \
        f'the throw table and cut odds stopped paying for themselves: {got} against {raw}'
