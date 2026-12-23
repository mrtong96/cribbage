"""
Training on a discard model's keeps rather than on the first four cards dealt (§9.14, §10.1).

**The property that matters is distributional.** The kernel picks a keep per deal, and what the
tail learns is decided by the *distribution* of holdings that produces -- so a rule stated in the
test ("always throw the two lowest ranks") has to come back out of a trained table as the holdings
that rule leaves behind, and nothing else.
"""
import collections
import itertools

import numpy as np
import pytest

from version_5.src.jit import play as kernel
from version_5.src.model.tabular import Tabular, keep_by
from version_5.src.rules.size import MINI

#: a hand class count large enough that every deal finds a row, keyed by nothing real: these
#: tables are stated by the test, which is the point
CLASSES = 4096


def table_for(rule, size) -> np.ndarray:
    """`(2, CLASSES, thrown)` of thrown ranks, the same rule for every class and both seats."""
    got = np.zeros((2, CLASSES, size.thrown), dtype=np.int64)
    got[:, :, 0], got[:, :, 1] = rule
    return got


def dealt_hands(size, n, seed):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(size.deck, size.dealt, replace=False)) for _ in range(n)]


# --- the selection itself -------------------------------------------------------------------

def test_it_drops_one_card_of_each_thrown_rank():
    """The rule is stated in ranks, so two cards of one rank are two different drops."""
    size = MINI
    row = np.array(sorted([0, 1, size.suits, size.suits + 1, 2 * size.suits, 3 * size.suits]),
                   dtype=np.int64)
    out = np.full(size.kept, kernel.EMPTY, dtype=np.int64)
    n = keep_by(row, size.dealt, size.kept, size.suits, 0, 0, out)
    assert n == size.kept
    kept = sorted(int(c) // size.suits for c in out[:n])
    assert kept == [1, 1, 2, 3], 'both rank-0 cards should have gone, and only those'


def test_a_rank_the_deal_does_not_hold_leaves_the_keep_short():
    """
    Which is how the caller knows to fall back rather than keeping a wrong hand.

    A table built from a hand's own class can never ask for a rank the hand lacks, so a short
    answer means the table and the deal disagree -- and silently keeping four arbitrary cards
    there would train the model on a holding no rule chose.
    """
    size = MINI
    row = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    out = np.full(size.kept, kernel.EMPTY, dtype=np.int64)
    assert keep_by(row, size.dealt, size.kept, size.suits, size.ranks - 1, size.ranks - 1,
                   out) != size.kept


@pytest.mark.parametrize('rule', [(0, 1), (0, 0), (2, 3)])
def test_the_keep_is_the_deal_less_the_thrown_ranks(rule):
    """Over real deals, against the rule worked out in Python rather than by the kernel."""
    size = MINI
    out = np.full(size.kept, kernel.EMPTY, dtype=np.int64)
    checked = 0
    for row in dealt_hands(size, 400, seed=4):
        n = keep_by(row, size.dealt, size.kept, size.suits, rule[0], rule[1], out)
        ranks = sorted(int(c) // size.suits for c in row)
        want = list(ranks)
        for one in rule:
            if one in want:
                want.remove(one)
        if len(want) != size.kept:
            assert n != size.kept, 'a deal missing a thrown rank must not report a full keep'
            continue
        assert n == size.kept
        assert sorted(int(c) // size.suits for c in out[:n]) == want
        checked += 1
    # how often a rule applies depends on the rule: (0, 1) wants an ace and a two, (0, 0) wants
    # two aces and gets them about a third of the time at MINI
    assert checked > 100, f'only {checked} deals exercised the modelled path'


# --- and what the trainer actually learns from --------------------------------------------------

def observed_holdings(model, size) -> collections.Counter:
    """
    The opening holdings a trained table records: keys with nothing laid and a full hand.

    The key carries the holding as a graded index, so the multiset is recovered by matching the
    index against every holding of `kept` ranks -- which at MINI is 70 of them.
    """
    from version_5.src.jit.ranking import graded_index

    want = {}
    for combo in itertools.combinations_with_replacement(range(size.ranks), size.kept):
        got = np.array(combo, dtype=np.int64)
        want[int(graded_index(got, size.kept, model._offsets, model._binom))] = combo
    seen = collections.Counter()
    live = np.nonzero(model.stamps == model.generation)[0]
    for slot in live:
        word = int(model.keys[slot])
        count = (word >> 1) & 0b11111
        holding = (word >> 6) & 0xFFF
        if count == 0 and holding in want:
            # weighted by visits, not by distinct key: a holding dealt a thousand times and one
            # dealt once are one key each, and it is the deal distribution being tested
            seen[want[holding]] += int(model.visits[slot].sum())
    return seen


def test_the_holdings_a_rule_leaves_are_the_holdings_the_table_records():
    """
    **The distributional claim, end to end, against the rate the rule can actually apply.**

    Under "always throw two aces" a deal holding two of them keeps none, and a deal holding fewer
    cannot apply the rule at all and falls back to a uniform keep. So the opening holdings that
    still contain an ace are the fallback's, and the test has to predict how many that is rather
    than assume it is none -- which is why the applicable rate is measured here from `keep_by`
    over the same deals instead of being asserted as a constant.
    """
    size = MINI
    keeps = table_for((0, 0), size)
    out = np.full(size.kept, kernel.EMPTY, dtype=np.int64)
    deals = dealt_hands(size, 4_000, seed=17)
    applied = np.mean([keep_by(row, size.dealt, size.kept, size.suits, 0, 0, out) == size.kept
                       for row in deals])
    assert 0.1 < applied < 0.9, f'a rate of {applied:.2f} makes this test prove little either way'

    modelled = Tabular(size)
    modelled.train(60_000, temperature=1.0, seed=3, keeps=keeps, blend=1.0)
    uniform = Tabular(size)
    uniform.train(60_000, temperature=1.0, seed=3)
    got, plain = observed_holdings(modelled, size), observed_holdings(uniform, size)
    assert got and plain, 'neither run recorded an opening holding, so nothing was compared'

    mine = sum(n for hand, n in got.items() if 0 in hand) / sum(got.values())
    theirs = sum(n for hand, n in plain.items() if 0 in hand) / sum(plain.values())
    assert theirs > 0.1, 'a uniform keep should hold aces often, or the test proves nothing'
    assert mine <= theirs * (1.0 - applied) * 1.35, (
        f'{mine:.3f} of modelled holdings hold an ace against {theirs:.3f} uniform, with the '
        f'rule applicable {applied:.0%} of the time -- too many aces survived')


def test_a_blend_of_zero_is_the_run_that_was_made_before_any_of_this():
    """The default has to be bit-identical, or every artifact built so far silently changes."""
    size = MINI
    keeps = table_for((0, 0), size)
    plain = Tabular(size)
    a = plain.train(30_000, temperature=1.0, seed=9)
    blended = Tabular(size)
    b = blended.train(30_000, temperature=1.0, seed=9, keeps=keeps, blend=0.0)
    assert (a.keys, a.decisions, a.unvisited) == (b.keys, b.decisions, b.unvisited)
    assert np.array_equal(plain.keys, blended.keys)


def test_a_blend_above_zero_needs_a_table():
    with pytest.raises(ValueError, match='needs a keep table'):
        Tabular(MINI).train(100, temperature=1.0, seed=1, blend=0.5)
