"""
The frozen continuation (DESIGN.md §5.5, §5.6).

M9 is accepted on one property: **it agrees with the oracle's exhaustive play at mini sizes.** The
oracle here is `rules/play.Play` -- the slow, readable surface -- walked card by card with the same
policy, tallying awards in Python. If the compiled continuation and the readable rules disagree about
what a position is worth, one of them is wrong about the game, and everything the head is solved
against inherits it.

That comparison is the whole point of the milestone. The two properties §5.5 names are checked
alongside it, because both are easy to lose and neither fails loudly:

  * **score-free** -- a point pair comes back, never a win probability, so one evaluation serves all
    14,641 boards (§5.8);
  * **an expectation over the belief priors, not a minimax** -- each decision is taken from the
    acting seat's own information set, so a continuation cannot see the cards it is playing against.
"""
import numpy as np
import pytest

from version_5.src.jit import leaf as leafkernel
from version_5.src.jit import play as kernel
from version_5.src.model.tabular import Tabular
from version_5.src.model.tail import Pair, Tail
from version_5.src.rules.play import Play
from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.model import window
from version_5.src.rules.size import MINI, NARROW, STANDARD, Size
from version_5.src.state.solver import SolverState

TINY = Size(ranks=5, suits=3, dealt=4, kept=3, target=61, jack=None)


def trained(size, episodes=20_000, seed=3):
    model = Tabular(size, capacity=1 << 15)
    model.train(episodes, seed=seed)
    return model


def by_the_rules(model, play):
    """
    The oracle: the **expectation** over every line the model ties on, by recursion through the
    readable rules.

    Deliberately the slow surface (§7.1), and deliberately recursive where the kernel is iterative.
    It shares the *policy* with the kernel -- it has to, or the two would be playing different games
    -- but nothing else: the rules, the awards, the tally and the way the mixture is enumerated are
    all separate implementations, which is what makes agreeing with it worth something.

    A tie is where the model has no preference, so every tied card is followed and the results are
    averaged. Resolving one arbitrarily is what §5.5 forbids and what `Tabular.preferred` exists to
    prevent.
    """
    view = SolverState.at_play(play, {s: 0 for s in SEAT_SLOTS}, 0,
                               {Seat.PONE: (), Seat.DEALER: ()}).asked()
    tied = model.preferred(view)
    pone = dealer = 0.0
    for card in tied:
        branch = Play(play.hand(Seat.PONE), play.hand(Seat.DEALER), play.size)
        branch.hands[:] = play.hands
        branch.series[:] = play.series
        branch.state[:] = play.state
        branch._history.extend(play._history)
        got = {Seat.PONE: 0, Seat.DEALER: 0}
        for award in branch.lay(card):
            got[award.seat] += award.points
        if branch.done:
            pone += got[Seat.PONE] / len(tied)
            dealer += got[Seat.DEALER] / len(tied)
        else:
            below = by_the_rules(model, branch)
            pone += (got[Seat.PONE] + below[0]) / len(tied)
            dealer += (got[Seat.DEALER] + below[1]) / len(tied)
    return pone, dealer


def deal_pairs(size, count, seed=0):
    """Disjoint holdings for the two seats, drawn without a deck so the fixtures stay small."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        cards = rng.permutation(size.deck)[:2 * size.kept]
        out.append((tuple(sorted(int(c) for c in cards[:size.kept])),
                    tuple(sorted(int(c) for c in cards[size.kept:]))))
    return out


# --- M9's acceptance --------------------------------------------------------------------------

@pytest.mark.parametrize('size', [MINI, TINY], ids=['mini', 'tiny'])
def test_the_continuation_agrees_with_the_readable_rules(size):
    """
    The milestone's stated property, over real holdings from a trained model.

    Both sides play the same policy; only the rules engine differs. A disagreement means the kernel
    and `rules/play.py` do not describe the same game, which is the failure §6.5 exists to prevent.
    """
    model = trained(size)
    tail = Tail(model)
    checked = 0
    for pone, dealer in deal_pairs(size, 60, seed=11):
        got = tail.of(Play(pone, dealer, size))
        expected = by_the_rules(model, Play(pone, dealer, size))
        assert got.pone == pytest.approx(expected[0]) and got.dealer == pytest.approx(expected[1]), (
            f'{pone} against {dealer}: kernel said {got}, the rules said {expected}')
        checked += 1
    assert checked == 60


def test_it_agrees_from_positions_part_way_through_the_play():
    """
    §5.5 evaluates the tail *after four lays*, not from the start, so the interesting agreement is
    from a position mid-hand -- where a series is already down, a count is standing, and the go rule
    may already have fired.
    """
    model = trained(MINI)
    tail = Tail(model)
    checked = 0
    for pone, dealer in deal_pairs(MINI, 40, seed=12):
        started = Play(pone, dealer, MINI)
        for _ in range(2):                       # two lays down, then evaluate the remainder
            if started.done:
                break
            started.lay(model.act(SolverState.at_play(
                started, {s: 0 for s in SEAT_SLOTS}, 0,
                {Seat.PONE: (), Seat.DEALER: ()}).asked()))
        if started.done:
            continue

        snapshot = (np.array(started.hands), np.array(started.series), np.array(started.state))
        got = tail.of(started)

        replayed = Play(pone, dealer, MINI)
        replayed.hands[:] = snapshot[0]
        replayed.series[:] = snapshot[1]
        replayed.state[:] = snapshot[2]
        expected = by_the_rules(model, replayed)
        assert got.pone == pytest.approx(expected[0])
        assert got.dealer == pytest.approx(expected[1])
        checked += 1
    assert checked > 20, 'too few mid-hand positions survived to be a test'


def test_the_tail_does_not_advance_the_play_it_was_asked_about():
    """
    The head asks one position about many holdings, so an evaluation that consumed the position
    would answer the first question and corrupt the rest.
    """
    play = Play((0, 3, 7), (11, 13, 17), TINY)
    tail = Tail(trained(TINY))
    before = (play.hands.copy(), play.series.copy(), play.state.copy(), play.total, play.done)
    tail.of(play)
    assert np.array_equal(play.hands, before[0])
    assert np.array_equal(play.series, before[1])
    assert np.array_equal(play.state, before[2])
    assert play.total == before[3] and play.done == before[4]


def test_the_same_position_evaluates_the_same_way_twice():
    """Greedy serving means a pair of holdings has one continuation, not a distribution over them."""
    tail = Tail(trained(MINI))
    for pone, dealer in deal_pairs(MINI, 20, seed=13):
        first = tail.of(Play(pone, dealer, MINI))
        second = tail.of(Play(pone, dealer, MINI))
        assert (first.pone, first.dealer) == (second.pone, second.dealer)


# --- §5.5's two properties ----------------------------------------------------------------------

def test_what_comes_back_is_a_point_pair_and_not_a_win_probability():
    """
    §5.5's score-free constraint. The board enters at §5.6 and nowhere earlier, which is what lets
    one continuation serve all 14,641 boards rather than being recomputed per board (§5.8).
    """
    got = Tail(trained(MINI)).of(Play((0, 4, 8, 12), (1, 5, 9, 13), MINI))
    assert not hasattr(got, 'win') and not hasattr(got, 'board')
    assert got.differential == got.pone - got.dealer
    assert got.pone >= 0 and got.dealer >= 0


def test_the_value_is_fractional_exactly_where_the_model_ties():
    """
    §5.5's continuation is an **expectation**, so an integral value would mean ties were being
    resolved by something other than the model -- for a greedy argmax, by the order the ranks happen
    to be enumerated in. Measured at **31.6% of tail decisions**, so it is not a corner case.

    version_4 records the same property from the other side: "a tail expectation is fractional
    wherever the frozen policy ties", and it keeps the fraction as a *signal* of exactly that.
    """
    model = trained(MINI)
    tail = Tail(model)
    single, mixed = 0, 0
    for pone, dealer in deal_pairs(MINI, 40, seed=14):
        got = tail.of(Play(pone, dealer, MINI))
        if got.mixed:
            mixed += 1
            # a mixture of integer lines is fractional unless the lines happen to agree
            assert got.lines > 1
        else:
            single += 1
            assert got.pone == int(got.pone) and got.dealer == int(got.dealer), (
                'an unmixed line awards whole points')
    assert mixed > 0, 'no position tied, so the mixing is untested'
    assert single + mixed == 40


def test_a_single_line_still_awards_exactly_what_the_play_awarded():
    """
    Where the model does not tie there is one line, and it must be the one the rules produce. This
    is the half of the old check that survives the move to an expectation.
    """
    model = trained(MINI)
    tail = Tail(model)
    checked = 0
    for pone, dealer in deal_pairs(MINI, 40, seed=14):
        got = tail.of(Play(pone, dealer, MINI))
        if got.mixed:
            continue
        awarded = {Seat.PONE: 0, Seat.DEALER: 0}
        walked = Play(pone, dealer, MINI)
        while not walked.done:
            view = SolverState.at_play(walked, {s: 0 for s in SEAT_SLOTS}, 0,
                                       {Seat.PONE: (), Seat.DEALER: ()}).asked()
            for award in walked.lay(model.act(view)):
                awarded[award.seat] += award.points
        assert got.pone == awarded[Seat.PONE]
        assert got.dealer == awarded[Seat.DEALER]
        checked += 1
    assert checked > 0, 'every position tied, so this checked nothing'


def test_the_continuation_reports_what_the_model_did_not_know():
    """
    §6.1's coverage contract, at the leaf. A continuation built on keys the model never learned is a
    continuation of *something*, and this number is how anyone would find out.
    """
    blank = Tabular(MINI, capacity=1 << 12)
    got = Tail(blank).of(Play((0, 4, 8, 12), (1, 5, 9, 13), MINI))
    assert got.unvisited > 0, 'an untrained model knows no keys at all'

    taught = Tail(trained(MINI, episodes=60_000))
    better = taught.of(Play((0, 4, 8, 12), (1, 5, 9, 13), MINI))
    assert better.unvisited <= got.unvisited


def test_every_card_is_played_out():
    """The continuation runs to the end of the play, not to some horizon (§6.4's "no horizon")."""
    model = trained(MINI)
    tail = Tail(model)
    for pone, dealer in deal_pairs(MINI, 20, seed=15):
        play = Play(pone, dealer, MINI)
        tail.of(play)
        finished = Play(pone, dealer, MINI)
        while not finished.done:
            finished.lay(model.act(SolverState.at_play(
                finished, {s: 0 for s in SEAT_SLOTS}, 0,
                {Seat.PONE: (), Seat.DEALER: ()}).asked()))
        assert kernel.spent(finished.hands), 'the walk must empty both hands'


def test_a_standard_size_position_resolves():
    """The mini sizes are where it is checkable; the standard size is where it has to run."""
    model = Tabular(STANDARD)
    model.train(50_000, seed=2)
    got = Tail(model).of(Play((0, 5, 9, 40), (1, 6, 10, 41), STANDARD))
    assert isinstance(got, Pair)
    assert got.pone + got.dealer > 0, 'some point is always awarded in a play (§3.4)'


# --- the play's *order*, which totals cannot see -------------------------------------------------

def crossed_by_the_rules(model, play, need, pone=0, dealer=0):
    """
    The chance the pone reaches `need` points before the dealer does, through the readable rules.

    The sibling of `by_the_rules`, and it exists because that one compares **totals** -- which is
    blind to the thing §5.6 is about. A continuation that awards the right points in the wrong order
    agrees on every total and answers the opposite question about who crossed first, and at a board
    near the target that is the whole value (§7.4 measured exactly this failure at `(120, 120)`).

    Every award from one lay goes to the seat that laid it, so a lay can be tallied whole and the
    crossing checked once per lay rather than once per award.
    """
    if play.done:
        return 1.0 if pone >= need and dealer < need else 0.0
    view = SolverState.at_play(play, {s: 0 for s in SEAT_SLOTS}, 0,
                               {Seat.PONE: (), Seat.DEALER: ()}).asked()
    tied = model.preferred(view)
    got = 0.0
    for card in tied:
        branch = Play(play.hand(Seat.PONE), play.hand(Seat.DEALER), play.size)
        branch.hands[:] = play.hands
        branch.series[:] = play.series
        branch.state[:] = play.state
        branch._history.extend(play._history)
        here_pone, here_dealer = pone, dealer
        for award in branch.lay(card):
            if award.seat is Seat.PONE:
                here_pone += award.points
            else:
                here_dealer += award.points
        if here_pone >= need and pone < need and here_dealer < need:
            got += 1.0 / len(tied)
        elif here_dealer >= need and dealer < need:
            continue
        else:
            got += crossed_by_the_rules(model, branch, need, here_pone,
                                        here_dealer) / len(tied)
    return got


def test_a_resumed_continuation_awards_a_pending_go_in_order():
    """
    **The regression `MINI` could not carry.** A continuation resumed where the seat named cannot
    play must award the go before anything that follows it, not after.

    `tail.resume` takes the turn from a window node, and `window.build` models a stuck seat with an
    edge rather than by moving the turn -- so the resumed state can name a seat that cannot act,
    which a line walked from the opening never does (`jit.play.lay` always leaves a playable turn).
    The pending go was then recorded after the next award instead of before it: the totals came out
    right and the ladder did not, so §5.6 credited the wrong seat.

    Run at `NARROW` because `MINI` has no such position at all -- zero go edges, zero stranded
    holdings -- and the standard size is too slow for a test. The rules side is asked about the
    settled position, which is the only one `rules.play.Play` can represent.
    """
    size = NARROW
    model = trained(size)
    tail = Tail(model)
    rng = np.random.default_rng(5)
    deck = np.arange(size.deck)
    checked = disagreed = 0

    for _ in range(400):
        cards = rng.permutation(deck)[:2 * size.kept]
        pone = tuple(sorted(int(c) for c in cards[:size.kept]))
        dealer = tuple(sorted(int(c) for c in cards[size.kept:]))
        play = Play(pone, dealer, size)
        for _ in range(window.PLIES):
            if play.done:
                break
            play.lay(model.act(SolverState.at_play(
                play, {s: 0 for s in SEAT_SLOTS}, 0,
                {Seat.PONE: (), Seat.DEALER: ()}).asked()))
        if play.done:
            continue

        # the seat the window would name is the one that did *not* lay last; the rules have already
        # moved past it when it cannot act, and that difference is the case under test
        named = Seat.PONE if play.state[kernel.LAST] == 1 else Seat.DEALER
        if named is play.turn:
            continue
        held = play.hand(named)
        if any(play.total + size.value(c // size.suits) <= size.limit for c in held):
            continue

        stale = Play(pone, dealer, size)
        stale.hands[:] = play.hands
        stale.series[:] = play.series
        stale.state[:] = play.state
        stale.state[kernel.TURN] = 0 if named is Seat.PONE else 1

        got = tail.of(stale)
        want = by_the_rules(model, play)
        assert got.pone == pytest.approx(want[0], abs=1e-9)
        assert got.dealer == pytest.approx(want[1], abs=1e-9)

        lines = tail.outcomes((stale.hands, stale.series, stale.state))
        mine, theirs, ladder, weight = lines
        first = sum(float(weight[k]) for k in range(len(weight))
                    if leafkernel.crossed_first(int(mine[k]), int(theirs[k]),
                                                ladder[k], 1, 1) == leafkernel.PONE)
        first /= float(weight.sum())
        truth = crossed_by_the_rules(model, play, 1)
        if abs(first - truth) > 1e-9:
            disagreed += 1
        checked += 1
        if checked >= 25:
            break

    assert checked >= 10, f'too few stranded positions to be a test ({checked})'
    assert disagreed == 0, (
        f'{disagreed} of {checked} resumed positions disagree with the rules about who crossed '
        f'first -- the pending go is being awarded out of order')
