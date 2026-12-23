"""
The crib, conditioned on both throws (DESIGN.md §5.4, §6.3, §10.1).

version_3 and version_4 both cached a `169 x 169` crib matrix and applied a per-hand blocking
correction to it; version_5 shipped M11 with neither, marginalising the opponent away instead. These
are the two artifacts that audit found missing, and the tests here are mostly about **what each one
is worth**, because "conceptually needed" is a claim that has to be measured.

The blocking is exact rather than statistical, and that is the point of testing it against brute
force: hold three fives and only one is left in the deck, so a `(5,5)` throw against you is
impossible. The correction produces hard zeros, not a reweighting.
"""
from itertools import combinations

import numpy as np
import pytest

from version_5.src.jit import show as kernel
from version_5.src.model import crib
from version_5.src.rules.cards import deck_of, parse
from version_5.src.rules.size import MINI, STANDARD, Size

SMALL = MINI


def cards(text, size=STANDARD):
    return tuple(parse(word, size) for word in text.split())


@pytest.fixture(scope='module')
def small():
    return crib.crib_for(SMALL)


@pytest.fixture(scope='module')
def standard():
    return crib.crib_for(STANDARD, workers=8)


def exact(throw, held, size):
    """The crib's distribution by enumeration: every opponent throw the hero has not blocked."""
    rules = kernel.rules_of(size)
    counts, ways = kernel.scratch_of(size)
    buffer = np.zeros(size.crib, dtype=np.int64)
    unseen = [card for card in deck_of(size) if card not in held]
    tally: dict[int, int] = {}
    for pair in combinations(unseen, size.thrown):
        buffer[:] = tuple(throw) + pair
        for starter in unseen:
            if starter in pair:
                continue
            got = int(kernel.score(buffer, size.crib, starter, rules, True, counts, ways))
            tally[got] = tally.get(got, 0) + 1
    total = sum(tally.values())
    return sum(got * n for got, n in tally.items()) / total


# --- blocking: inclusion/exclusion over the cards held --------------------------------------------

def test_holding_three_fives_makes_a_five_five_throw_impossible():
    """
    **A hard zero, not a reweighting**, which is why the correction is worth making exactly. Three
    fives held leaves one in the deck and a throw is two cards, so the class is unreachable.
    """
    per_class, per_card = crib.pair_counts(STANDARD)
    index = crib.indexer(STANDARD)
    five_five = index(cards('5S 5H'))
    assert per_class[five_five] == 6, 'four fives make six pairs in an untouched deck'

    held = cards('5S 5H 5D 2C 9H KD')
    assert crib.available(held, STANDARD, per_class, per_card, index)[five_five] == 0


@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_the_inclusion_exclusion_matches_brute_force_on_every_class(size):
    """
    Exact because a throw is exactly two cards: subtracting the per-card counts removes every pair
    containing a held card and removes the two-blocker pairs twice, so adding those back is the
    whole correction. A throw of three would need the next term; two does not.
    """
    per_class, per_card = crib.pair_counts(size)
    index = crib.indexer(size)
    rng = np.random.default_rng(0)
    deck = deck_of(size)

    for _ in range(8):
        held = tuple(int(c) for c in rng.permutation(deck)[:size.dealt])
        got = crib.available(held, size, per_class, per_card, index)

        want = np.zeros(crib.classes(size), dtype=np.int64)
        for pair in combinations([c for c in deck if c not in held], size.thrown):
            want[index(pair)] += 1
        assert np.array_equal(got, want)
        assert got.sum() == len(list(combinations(range(size.deck - size.dealt), size.thrown)))


def test_the_pair_tables_account_for_every_pair_in_the_deck():
    per_class, per_card = crib.pair_counts(STANDARD)
    assert per_class.sum() == 52 * 51 // 2
    assert per_card.sum() == 2 * per_class.sum(), 'each pair contains exactly two cards'


# --- the joint table ------------------------------------------------------------------------------

def test_the_joint_is_symmetric():
    """
    A crib does not record who contributed which pair, so the table cannot either. Checked on the
    dense counts, since symmetry is a property of the build rather than of how it is stored.
    """
    dense = crib.build(SMALL)
    assert np.array_equal(dense, dense.transpose(1, 0, 2, 3))


def test_the_score_axis_is_spikes_rather_than_a_spread():
    """
    **Why the table is stored sparse** (§6.8's density rule, reaching the opposite answer to the
    keep joint's). Both throw classes plus the starter's rank very nearly fix the crib score: the
    only freedom left is which suits realise the classes, and suits reach a crib score through the
    flush and his nobs alone. So a cell holds one or two spikes, never a spread.
    """
    dense = crib.build(SMALL)
    per_cell = (dense.reshape(-1, dense.shape[-1]) > 0).sum(axis=1)
    assert per_cell.max() <= 4, f'{per_cell.max()} distinct scores in one cell is not a spike'
    assert per_cell.mean() < 2.0

    score, weight, width = crib.compress(dense)
    assert width == dense.shape[-1]
    assert score.shape[-1] == per_cell.max()
    dense_bytes = dense.astype(np.float32).nbytes
    assert score.nbytes + weight.nbytes < dense_bytes / 3


@pytest.mark.parametrize('held_is_throw', [True, False])
def test_a_row_is_a_distribution(small, held_is_throw):
    held = tuple(range(SMALL.dealt))
    for throw in list(combinations(held, SMALL.thrown))[:5]:
        row = small.of(throw, throw if held_is_throw else held)
        assert (row >= 0).all()
        assert row.sum() == pytest.approx(1.0)


def test_the_marginal_is_the_joint_blocked_against_the_throw_alone(standard):
    """
    **§10.1's approximation, as one argument.** The basis M11 shipped conditioned on the hero's two
    thrown cards; this conditions on all six. They are otherwise the same contraction, so the
    marginal is reproducible exactly by passing the throw where the hand belongs -- which is the
    clearest statement available of what the marginal was assuming.
    """
    for text in ('5S 5H', '5S JS', '2S 3S', 'TS KS'):
        throw = cards(text)
        assert standard.mean(throw, throw) != pytest.approx(standard.mean(throw, throw + cards(
            '9H 9D 4C 4S')), abs=1e-6), 'blocking four more cards must move the answer'


def test_the_table_reproduces_the_known_crib_values(standard):
    """
    **A fact about cribbage, not about this code.** 5-5 is the best throw into a crib and a ten with
    a king near the worst, which is what every published crib table says. Read with `held` set to the
    throw alone, so the conditioning matches the tables being compared against.
    """
    got = {text: standard.mean(cards(text), cards(text))
           for text in ('5S 5H', '5S JS', '5S 6S', '2S 3S', '8S KS', 'TS KS')}
    assert got['5S 5H'] > got['5S JS'] > got['5S 6S'] > got['2S 3S'] > got['8S KS'] > got['TS KS']
    assert got['5S 5H'] == pytest.approx(8.99, abs=0.05)


def test_the_joint_beats_the_marginal_against_an_exact_evaluation(standard):
    """
    **What the blocking correction is worth**, measured rather than argued. Both are compared to the
    exact answer for a hand -- every opponent throw the hero has not blocked, every starter -- and
    the conditioned one must be closer, on the mean and at the worst.
    """
    rng = np.random.default_rng(0)
    deck = deck_of(STANDARD)
    marginal, blocked = [], []
    for _ in range(6):
        held = tuple(int(c) for c in rng.permutation(deck)[:STANDARD.dealt])
        throw = tuple(sorted(held[:STANDARD.thrown]))
        want = exact(throw, held, STANDARD)
        marginal.append(abs(standard.mean(throw, throw) - want))
        blocked.append(abs(standard.mean(throw, held) - want))

    assert np.mean(blocked) < np.mean(marginal)
    assert max(blocked) < max(marginal)


def test_the_opponents_policy_moves_the_answer(small):
    """
    The second correction: a villain who throws junk makes the dealer's crib worth less than a
    uniform villain would. Asserted as a direction, since the magnitude is the policy's business.
    """
    held = tuple(range(SMALL.dealt))
    throw = held[:SMALL.thrown]

    # pick from the classes this hand does *not* block, so the test measures the policy rather than
    # the fallback -- pointing a policy at a blocked class is the previous test's business
    reachable = np.flatnonzero(small.weights(held) > 0)
    means = {}
    for c in reachable:
        pointed = np.zeros(crib.classes(SMALL))
        pointed[c] = 1.0
        means[int(c)] = small.mean(throw, held, pointed)
    best, worst = max(means, key=means.get), min(means, key=means.get)

    def pointed(at):
        got = np.zeros(crib.classes(SMALL))
        got[at] = 1.0
        return small.mean(throw, held, got)

    assert pointed(best) > small.mean(throw, held) > pointed(worst), (
        'a generous villain and a stingy one must bracket the uniform answer')


def test_a_blocked_class_contributes_nothing(standard):
    """
    The whole point of the exact correction: a class the opponent cannot hold must not appear in the
    mixture at all, whatever the policy says about it.
    """
    held = cards('5S 5H 5D 2C 9H KD')
    index = crib.indexer(STANDARD)
    only_fives = np.zeros(crib.classes(STANDARD))
    only_fives[index(cards('5S 5H'))] = 1.0

    weights = standard.weights(held, only_fives)
    assert weights[index(cards('5S 5H'))] == 0.0
    assert weights.sum() == pytest.approx(1.0), 'an impossible policy falls back, it does not vanish'


# --- the build (§6.7, §6.8) -----------------------------------------------------------------------

def test_workers_change_nothing_but_the_wall_clock():
    assert np.array_equal(crib.build(SMALL), crib.build(SMALL, workers=4))


def test_the_starter_is_conditioned_on_the_hand_and_on_the_class_ranks(small):
    """
    §10.1's last crib bias: a table summed over every card not in the crib lets the hero's own kept
    cards be cut. `starters` reweights the ranks by what is genuinely left, per throw class -- exact
    on ranks, because a class fixes which two the opponent threw even though it fixes no suit.
    """
    held = tuple(range(SMALL.dealt))
    got = small.starters(held)
    assert got.shape == (crib.classes(SMALL), SMALL.ranks)
    assert np.allclose(got.sum(axis=1), 1.0)

    # a rank the hero holds every copy of cannot be cut at all
    counts = np.zeros(SMALL.ranks)
    for card in held:
        counts[card // SMALL.suits] += 1
    for rank in np.flatnonzero(counts == SMALL.suits):
        assert (got[:, rank] == 0).all(), 'every copy of that rank is in the hero\'s hand'

    # a class's own two ranks are one scarcer than the hand alone would say, because the opponent
    # is holding them: that is what makes the conditioning exact on ranks
    index = crib.indexer(SMALL)
    pair = index((SMALL.suits * 1, SMALL.suits * 2))
    plain = np.zeros(SMALL.ranks)
    for card in range(SMALL.deck):
        if card not in held:
            plain[card // SMALL.suits] += 1
    plain /= plain.sum()
    assert got[pair][1] < plain[1] and got[pair][2] < plain[2]


def test_the_table_round_trips_through_an_artifact(tmp_path):
    path = tmp_path / 'crib.npz'
    first = crib.crib_for(SMALL, path)
    assert path.exists()
    second = crib.crib_for(SMALL, path)
    assert np.array_equal(first.score, second.score)
    assert np.array_equal(first.weight, second.weight)
    assert first.width == second.width


def test_a_table_keyed_to_another_size_is_rebuilt_rather_than_served(tmp_path):
    """§6.7: a stale artifact is regenerated by `cached`, never handed over as if it fitted."""
    path = tmp_path / 'crib.npz'
    crib.crib_for(SMALL, path)
    other = Size(ranks=4, suits=4, dealt=4, kept=2, target=61, jack=None)
    got = crib.crib_for(other, path)
    assert got.score.shape[0] == crib.classes(other) != crib.classes(SMALL)


def test_a_conditional_distribution_is_not_blocked_twice(standard):
    """
    **Two kinds of opponent distribution, and telling them apart is load-bearing.** One is measured
    over an untouched deck and has to be reweighted by what this hand blocks; the other already knows
    what this hand blocks. Reweighting the second biases it toward classes with a high availability
    ratio -- measured at **0.057 points** when it happened by mistake, which is small enough to look
    like agreement and large enough to matter against §4.5's budget.
    """
    held = cards('5S 5H JD 8C 2H 9S')
    per_class, per_card = crib.pair_counts(STANDARD)
    index = crib.indexer(STANDARD)

    # a distribution that already knows what is blocked: uniform over exactly the reachable pairs
    reachable = crib.available(held, STANDARD, per_class, per_card, index).astype(float)
    conditional = reachable / reachable.sum()

    passed = standard.weights(held, conditional, conditioned=True)
    assert np.allclose(passed, conditional), 'a conditional distribution must be used as given'

    reweighted = standard.weights(held, conditional, conditioned=False)
    assert not np.allclose(reweighted, conditional), 'the ratio must actually do something'
    assert np.abs(reweighted - conditional).sum() > 0.01


def test_a_conditional_distribution_is_still_masked_by_what_is_blocked(standard):
    """The mask stays on as a *check*: a conditional distribution should already be zero there."""
    held = cards('5S 5H 5D 2C 9H KD')
    index = crib.indexer(STANDARD)
    wrong = np.zeros(crib.classes(STANDARD))
    wrong[index(cards('5S 5H'))] = 0.5
    wrong[index(cards('2S 3S'))] = 0.5

    got = standard.weights(held, wrong, conditioned=True)
    assert got[index(cards('5S 5H'))] == 0.0, 'three fives held leaves no five-five to throw'
    assert got.sum() == pytest.approx(1.0)


def test_by_starter_remixes_to_the_row_it_refines(small):
    """
    `row` mixes the starter away and `by_starter` holds it. They are the same contraction, so
    weighting the second by how the starter is distributed has to give back the first -- otherwise
    the refinement is a different table rather than a finer one.
    """
    held = tuple(deck_of(SMALL))[:SMALL.dealt]
    small.begin(held)
    throw = held[:SMALL.thrown]

    rows = small.by_starter(throw)
    live = rows.sum(axis=1) > 0
    assert live.any()
    assert rows[live].sum(axis=1) == pytest.approx(1.0)

    weights, spread = small._parts
    share = (weights[:, None] * spread).sum(axis=0)
    back = (rows * share[:, None]).sum(axis=0)
    back /= back.sum()
    # the mixture is carried at float32 (§6.9), so the remix matches to that and not to float64
    assert back == pytest.approx(small.row(throw), abs=1e-6)


def test_by_starter_actually_conditions(small):
    """If every starter gave the same row there would be nothing here to condition on."""
    held = tuple(deck_of(SMALL))[:SMALL.dealt]
    small.begin(held)
    rows = small.by_starter(held[:SMALL.thrown])
    live = rows[rows.sum(axis=1) > 0]
    assert len(live) > 1
    assert not np.allclose(live, live[0]), 'the cut must change the crib'


def test_by_starter_needs_a_hand_first():
    fresh = crib.crib_for(SMALL)
    with pytest.raises(ValueError):
        fresh.by_starter(tuple(deck_of(SMALL))[:SMALL.thrown])
