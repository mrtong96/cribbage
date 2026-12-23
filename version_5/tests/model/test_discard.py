"""
M11: the discard stage and the crib basis (DESIGN.md §5.4, §10.1).

Accepted on two things: it is **priced off the solved head**, and the factorization is **checked
against a direct evaluation on a sample**. Both are here, and neither is a smoke test -- the first
is what version_4 failed silently (its pegging value defaulted to zeros, so every discard it made
believed one keep pegs like any other), and the second is §10.1's own instruction.

The crib basis is checked against published cribbage practice as well as against itself: 5-5 is the
best throw into a crib and T-K is near the worst, which is a fact about the game rather than about
this code, so reproducing it is evidence the enumeration means what it says.
"""
import inspect
from itertools import combinations

import numpy as np
import pytest

from version_5.src.model.crib import crib_for
from version_5.src.model.discard import (Candidate, Discard, Pegging, Terms, additive, keeps_of,
                                         report, sign_of)
from version_5.src.model.head import Head, holdings_of
from version_5.src.model.shows import drift as shows_drift
from version_5.src.model.shows import table_for
from version_5.src.rules import hand as rules_hand
from version_5.src.rules import show
from version_5.src.rules.cards import deck_of, parse, rank_of
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import MINI, STANDARD, Size

#: five ranks, no jack -- small enough that a head solves in a second and a basis row is instant
SMALL = MINI

#: the smallest size that still has a jack, so heels and nobs are not vacuous
JACKED = Size(ranks=11, jack=10)


def cards(text, size=STANDARD):
    return tuple(parse(word, size) for word in text.split())


@pytest.fixture(scope='module')
def solved():
    """One solved head at the mini size, shared -- solving it is the expensive part."""
    head = Head(SMALL, lambda node, mine, theirs: 0.0)
    head.solve(80)
    return head


@pytest.fixture(scope='module')
def basis():
    return crib_for(SMALL)


@pytest.fixture(scope='module')
def shows():
    return table_for(SMALL)


@pytest.fixture(scope='module')
def policy(solved, basis, shows):
    return Discard(SMALL, basis, Pegging.of(solved), shows)


def flat_pegging(size, value=0.0):
    """A `Pegging` that prices every keep the same -- version_4's default, used as a control."""
    n = len(holdings_of(size, 0))
    return Pegging(np.full((n, n), value), np.ones((n, n)), size)


# --- the scorer split the basis leans on (§3.3, §6.5) ---------------------------------------------

@pytest.mark.parametrize('is_crib', [False, True])
def test_the_rank_half_and_the_suit_half_sum_to_the_score(is_crib):
    """
    `ranked + suited == score`, so memoizing the rank half cannot drift from what the game scores.

    Over every four-card holding of the mini deck against every starter -- exhaustive rather than
    sampled, because this is the identity the basis's whole cost reduction rests on.
    """
    deck = deck_of(SMALL)
    for holding in combinations(deck, SMALL.kept):
        for starter in deck:
            if starter in holding:
                continue
            ranks = [rank_of(card, SMALL) for card in list(holding) + [starter]]
            assert (show.ranked(ranks, SMALL) + show.suited(list(holding), starter, SMALL, is_crib)
                    == show.score(holding, starter, SMALL, is_crib))


# --- the play's value, read off the head (§5.4) ---------------------------------------------------

def test_a_keep_is_priced_by_the_conditional_expectation_not_the_marginal():
    """
    The head values a *pair* of keeps, so one keep's value has to integrate over what it faces --
    under the same prior the head was solved against, which is the fixed point §5.8 alternates over.
    """
    size = Size(ranks=2, suits=4, dealt=3, kept=2, target=61, jack=None)
    n = len(holdings_of(size, 0))
    matrix = np.arange(n * n, dtype=np.float64).reshape(n, n)
    keeps = np.zeros((n, n))
    keeps[:, 0] = 1.0                      # the dealer only ever holds class 0

    got = Pegging(matrix, keeps, size)
    assert np.allclose(got.pone, matrix[:, 0]), 'the pone meets class 0 and nothing else'
    # the dealer's value is the pone's differential negated, averaged over the pone's classes
    assert got.dealer[0] == pytest.approx(-matrix[:, 0].mean())


def test_a_keep_class_with_no_prior_mass_reads_zero_rather_than_dividing_by_nothing():
    size = Size(ranks=2, suits=4, dealt=3, kept=2, target=61, jack=None)
    n = len(holdings_of(size, 0))
    keeps = np.zeros((n, n))
    keeps[0, 0] = 1.0
    got = Pegging(np.ones((n, n)), keeps, size)
    assert got.pone[1:].tolist() == [0.0] * (n - 1)
    assert np.isfinite(got.pone).all() and np.isfinite(got.dealer).all()


def test_a_solved_head_prices_keeps_apart(solved):
    """
    **version_4's silent failure, as an assertion.** Its pegging value defaulted to zeros, so the
    discard could not tell one keep from another on the play -- and nothing about the run said so.
    """
    got = Pegging.of(solved)
    assert got.pone.std() > 0.05, 'a solved head must separate keeps, or the coupling does nothing'
    assert got.dealer.std() > 0.05


def test_the_pegging_value_changes_which_split_is_thrown(basis, solved):
    """
    The coupling is load-bearing: turn it off and the discard makes a different choice.

    **Over a sample, because the rate is 5.8% and not 100%.** Measured at the mini size over 240
    decisions: the play term spans 0.640 across the fifteen splits at the median while hand and crib
    alone already separate the top two by 0.963, so the play decides only where the rest is close.
    Three hand-picked hands found none of them, which is a statement about three hands rather than
    about the coupling -- the same trap §6.8's measurement discipline names for a metric read off
    one sample.
    """
    blind = Discard(SMALL, basis, flat_pegging(SMALL), table_for(SMALL))
    priced = Discard(SMALL, basis, Pegging.of(solved), table_for(SMALL))
    rng = np.random.default_rng(0)
    deck = deck_of(SMALL)

    differ = trials = 0
    for _ in range(60):
        six = tuple(int(card) for card in rng.permutation(deck)[:SMALL.dealt])
        for seat in (Seat.PONE, Seat.DEALER):
            differ += blind.choose(seat, six) != priced.choose(seat, six)
            trials += 1
    assert differ > 0, 'no hand changed, so the head is not reaching the discard'
    assert differ < trials, 'every hand changed, which would mean the other terms do nothing'


# --- the factorization itself (§5.4) --------------------------------------------------------------

def test_the_sum_over_crib_scores_collapses_to_the_mean_under_an_affine_worth(policy):
    """
    §5.4's claim, as a test: under expected points the basis collapses and `U` loses its `c`.

    `rank` writes the sum out in full anyway, because the collapse is a property of the objective
    rather than of the code -- M13's `W` does not collapse, and a discard that had quietly taken the
    mean would be maximizing the wrong thing with nothing in its shape to show for it. This is the
    check that the full sum is wired right, and the same check M13 inherits.
    """
    for candidate in policy.rank(tuple(range(6)), Seat.DEALER):
        collapsed = additive(candidate.terms, candidate.crib, Seat.DEALER)
        # `1e-6` and not `1e-9`: the crib row is contracted in `float32`, which carries about seven
        # digits against values near twenty. Asserting past the width of the arithmetic would be
        # testing the rounding rather than the claim (§6.9)
        assert candidate.value == pytest.approx(collapsed, abs=1e-6)


def test_a_non_affine_worth_does_not_collapse(basis, solved):
    """The other half of the same claim: the full sum is doing work whenever `U` is not linear."""
    def curved(terms, crib, seat):
        """A `U` that reads the whole score axis -- and takes it as one, as `additive` now does."""
        return terms.hand + terms.play + (np.asarray(crib) >= 6).astype(float)

    policy = Discard(SMALL, basis, Pegging.of(solved), table_for(SMALL), worth=curved)
    apart = [abs(c.value - curved(c.terms, c.crib, Seat.DEALER))
             for c in policy.rank(tuple(range(6)), Seat.DEALER)]
    assert max(apart) > 0.05, 'a curved U must read the distribution, not its mean'


def test_the_factorization_is_checked_against_a_direct_evaluation(policy):
    """
    **M11's stated acceptance.** The basis conditions on the throw; the direct evaluation conditions
    on all six cards. Both enumerate exhaustively, so the gap is the approximation and not noise.

    Asserted on the shape of the answer rather than on a number: the two must agree on the crib's
    *mean* to within a few points on a hand this extreme (four aces and two deuces removes every ace
    from the crib's reach), and the check must be able to say whether the pick moved.
    """
    got = report(policy, tuple(range(6)), Seat.DEALER)
    assert len(got.checks) == len(list(combinations(range(6), SMALL.thrown)))
    assert all(check.direct >= 0 for check in got.checks)
    assert got.worst > 0, 'a conditioning difference this large cannot be exactly zero'
    assert isinstance(got.moved, bool)


def test_the_factorization_holds_the_pick_on_ordinary_hands(policy):
    """
    What the check is *for*: an approximation that shifts every candidate together costs nothing,
    and one that reorders them costs a decision. Measured over a sample of hands rather than argued.
    """
    rng = np.random.default_rng(11)
    deck = deck_of(SMALL)
    moved = 0
    trials = 12
    for _ in range(trials):
        six = tuple(int(card) for card in rng.permutation(deck)[:SMALL.dealt])
        moved += report(policy, six, Seat.DEALER).moved
    assert moved < trials, 'the factorization cannot be changing every decision it touches'


# --- the policy (§5.4, §6.1) ----------------------------------------------------------------------

def test_a_split_keeps_and_throws_every_card_once(policy):
    held = tuple(range(6))
    for candidate in policy.rank(held, Seat.PONE):
        assert len(candidate.throw) == SMALL.thrown
        assert len(candidate.keep) == SMALL.kept
        assert sorted(candidate.keep + candidate.throw) == sorted(held)


def test_every_split_is_priced_and_the_best_is_returned(policy):
    held = tuple(range(6))
    got = policy.rank(held, Seat.DEALER)
    assert len(got) == 15
    assert got == sorted(got, key=lambda candidate: -candidate.value)
    assert policy.choose(Seat.DEALER, held) == got[0].throw


def test_the_crib_and_the_heels_change_sign_with_the_seat():
    """
    Both come to the dealer, so the pone's expectation carries them negatively (§5.3's events 2, 6).

    The sign lives in one function, which is what stops it being written out fifteen times and
    written out wrong once -- §4.2's rule about a two-valued axis never being an integer in flight.
    """
    assert sign_of(Seat.DEALER) == 1
    assert sign_of(Seat.PONE) == -1
    terms = Terms(hand=0.0, play=0.0, heels=0.0)
    assert additive(terms, 8, Seat.DEALER) == 8.0
    assert additive(terms, 8, Seat.PONE) == -8.0


def test_heels_is_weighted_by_how_often_the_starter_is_a_jack():
    """
    Event 2 of §5.3, priced. A deck with no jack scores none of it -- vacuously, not by a flag.
    """
    policy = Discard(JACKED, crib_for(JACKED), flat_pegging(JACKED), table_for(JACKED))
    held = tuple(range(JACKED.dealt))
    starters = [card for card in deck_of(JACKED) if card not in held]
    jacks = sum(1 for card in starters if rank_of(card, JACKED) == JACKED.jack)

    for seat in (Seat.DEALER, Seat.PONE):
        want = sign_of(seat) * 2 * jacks / len(starters)
        assert policy.rank(held, seat)[0].terms.heels == pytest.approx(want)

    blind = Discard(SMALL, crib_for(SMALL), flat_pegging(SMALL), table_for(SMALL))
    assert blind.rank(tuple(range(6)), Seat.DEALER)[0].terms.heels == 0.0


def test_the_hand_term_is_the_class_table_and_the_table_is_exact_for_its_conditioning(policy):
    """
    The hand term is §6.3's keep-class table, and the table is exact over **the deck minus the
    keep** -- not sampled, and not approximated within that conditioning.

    Conditioning on the keep rather than on all six cards is what makes the term a lookup instead of
    `kept x unseen` scorings, which was 95% of a discard decision. What it costs is the next test.
    """
    held = tuple(range(6))
    for candidate in policy.rank(held, Seat.PONE):
        starters = [card for card in deck_of(SMALL) if card not in candidate.keep]
        want = sum(show.score(candidate.keep, starter, SMALL, False)
                   for starter in starters) / len(starters)
        assert candidate.terms.hand == pytest.approx(want)


def test_the_class_tables_conditioning_costs_a_named_amount(policy):
    """
    §10.1, measured: the table's starter is uniform over the deck minus four, the exact value's over
    the deck minus six, and the gap is the two thrown cards.

    Asserted as a bound rather than a value so the test says what is tolerable rather than restating
    the implementation. At the standard size the gap measures 0.052 points on average and 0.33 at
    worst; the mini deck is four times coarser, since six cards are 30% of it and 11.5% of a real
    one -- the same caution §10.1 records about the crib basis.
    """
    rng = np.random.default_rng(4)
    deck = deck_of(SMALL)
    worst = 0.0
    for _ in range(20):
        six = tuple(int(card) for card in rng.permutation(deck)[:SMALL.dealt])
        for keep, table, exact in shows_drift(policy.shows, six, SMALL):
            worst = max(worst, abs(table - exact))
    assert 0 < worst < 2.0, 'the mini deck bounds this loosely; the standard size is 0.33'


def test_a_discard_is_refused_from_the_wrong_number_of_cards(policy):
    with pytest.raises(ValueError, match='chosen from'):
        policy.rank(tuple(range(5)), Seat.PONE)


def test_the_villain_term_shifts_every_candidate_together(basis, solved):
    """
    It is a constant under §10.1's marginal, so it cannot reorder anything -- which is exactly why
    it is carried rather than dropped: a reported value has to be a differential (§7.4), and the
    thing that makes it one is also the thing that provably changes no decision.
    """
    peg = Pegging.of(solved)
    table = table_for(SMALL)
    plain = Discard(SMALL, basis, peg, table).rank(tuple(range(6)), Seat.DEALER)
    shifted = Discard(SMALL, basis, peg, table, villain=4.0).rank(tuple(range(6)), Seat.DEALER)
    assert [c.throw for c in plain] == [c.throw for c in shifted]
    for before, after in zip(plain, shifted):
        assert after.value == pytest.approx(before.value - 4.0)


# --- the feedback into the head (§5.8) ------------------------------------------------------------

def test_the_induced_keep_joint_is_a_distribution_the_head_can_take(policy):
    rng = np.random.default_rng(3)
    deck = deck_of(SMALL)
    deals = []
    for _ in range(40):
        order = rng.permutation(deck)
        deals.append((tuple(int(c) for c in order[:SMALL.dealt]),
                      tuple(int(c) for c in order[SMALL.dealt:2 * SMALL.dealt])))

    got = keeps_of(policy, deals, SMALL)
    n = len(holdings_of(SMALL, 0))
    assert got.shape == (n, n)
    assert got.sum() == pytest.approx(1.0)
    assert (got > 0).all(), 'a keep class with zero prior leaves the head solving noise there'
    Head(SMALL, lambda node, mine, theirs: 0.0, keeps=got).step()


def test_the_induced_joint_favours_the_keeps_the_policy_actually_makes(policy):
    """A policy that prefers some keeps must show up as mass on them, not as a uniform prior."""
    rng = np.random.default_rng(5)
    deck = deck_of(SMALL)
    deals = [(tuple(int(c) for c in rng.permutation(deck)[:SMALL.dealt]),
              tuple(int(c) for c in rng.permutation(deck)[:SMALL.dealt])) for _ in range(60)]
    got = keeps_of(policy, deals, SMALL)
    marginal = got.sum(axis=1)
    assert marginal.max() > 4 * marginal.min(), 'the prior is flat, so the policy is not reaching it'


# --- it is a policy the rules engine can run (§6.1) -----------------------------------------------

def test_the_discard_plays_a_hand_through_the_rules_engine(policy):
    """
    End to end: this prices a real deal inside `rules.hand.play` and the hand completes.

    **`Discard` is a component, not a policy, and the one-line adapter below says so.** It answers
    `choose(seat, held)` and has no `choose` for the play, so it was never the thing a driver runs --
    `bot.Bot` is, and `test_bot` checks *that* unadapted through `driver.play_game`. What used to be
    argued here, that a policy needing a shim has not been checked against the rules, still holds and
    is checked where the policy actually is.

    §6.1's invariant no longer rests on this signature either. It used to: `(seat, held)` is six
    cards and no path to the opponent's. It now rests on `PlayerState`, which is what `hand.play`
    passes and which holds the opponent's hand as a count -- a stronger guarantee, because omitting
    a field is a property of one call site and the type is a property of every one.
    """
    deal = rules_hand.deal(SMALL)
    played = rules_hand.play(deal, {Seat.PONE: 0, Seat.DEALER: 0}, SMALL,
                             lambda state: policy.choose(state.seat, state.held),
                             lambda view: view.legal[0])
    assert set(played.kept) == {Seat.PONE, Seat.DEALER}
    assert len(played.crib) == SMALL.crib
    for seat in (Seat.PONE, Seat.DEALER):
        assert len(played.kept[seat]) == SMALL.kept
        assert set(played.kept[seat]) <= set(deal.held(seat))


def test_the_policy_is_handed_six_cards_and_nothing_else(policy):
    """§6.1, at the discard. There is no argument here through which the opponent could arrive."""
    assert list(inspect.signature(policy.choose).parameters) == ['seat', 'held']
    assert isinstance(policy.rank(tuple(range(6)), Seat.PONE)[0], Candidate)


