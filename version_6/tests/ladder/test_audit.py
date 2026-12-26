"""
The model's own number, against what it is paid (M14 step 6, DESIGN.md §7.4).

What an audit has to get right is mostly bookkeeping, and bookkeeping fails quietly: a seat
orientation, a sign on the crib, a term read from the wrong chair. So most of what is pinned here
is **exact** -- the two seats' readings of one hand have to agree with each other, each row has to
combine into the total the objective says, and the residual on the total has to be the residuals
on the parts. None of those are statements about cribbage and all of them are statements about
whether the instrument can be believed.

The one statistical check is the one the instrument exists for: `own_show` is exact given the
keep, so its residual is the control arm, and a non-zero one is the harness rather than the model.
"""
import itertools

import numpy as np
import pytest

from version_6.src.bot.simple import Greedy
from version_6.src.bot.solved import Solved
from version_6.src.ladder import audit
from version_6.src.model import alternate, discard, fitted, solver
from version_6.src.rules.cards import deck_of
from version_6.src.rules.hand import Deal, Hand
from version_6.src.rules.seats import DEALER, PONE, Seat, slot_of
from version_6.src.rules.size import CRAMPED, MINI, STANDARD

STEPS = 60


@pytest.fixture(scope='module')
def model():
    """A short loop at `CRAMPED`, stored as the artifact a bot is built from."""
    size = CRAMPED
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(5)
    hands = [every[int(i)] for i in rng.choice(len(every), 60, replace=False)]
    window = alternate.window_of(size, 5)
    got = alternate.alternate(size, rounds=2, steps=STEPS, hands=hands, window=window)
    flat, tabulate = window
    prior = alternate.priors_of({seat: got[-1].tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    solve = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
    for _ in range(STEPS):
        solve.iterate()
    return fitted.of_round('audit-test', size, got[-1], solve, rounds=2, steps=STEPS, swept=60)


@pytest.fixture(scope='module')
def seats(model):
    """Two instances of one rung, which is what auditing a model against itself is."""
    first = Solved(model, seed=1)
    return first, Solved(model, layout=first.head.layout, seed=2)


@pytest.fixture(scope='module')
def got(seats):
    return audit.audited(seats[0], seats[1], CRAMPED, hands=300, seed=7)


def test_the_four_terms_recombine_into_what_the_model_published(seats, model):
    """
    **`expected` and `throws` are two readings of one pricing** and must not come apart.

    The audit compares the terms; a bot plays the total. If the terms it reports are not the
    terms the total was built from, every residual below is measuring the gap between two of the
    model's own statements rather than the gap between the model and the world.
    """
    size, bot = CRAMPED, seats[0]
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(3)
    for at in rng.choice(len(every), 12, replace=False):
        cards = every[int(at)]
        for seat in (Seat.PONE, Seat.DEALER):
            slot = slot_of(seat)
            #: the bot prices the hand's suit class, so the published total is the canonical hand's
            canon, onto = discard.suit_canonical(cards, size)
            back = {mine: card for card, mine in onto.items()}
            priced = discard.split_values(size, canon, slot, model.pairs, model.axes,
                                          room=bot.room, tables=model.tables[1 - slot])
            for (_, throw), value in priced.items():
                throw = tuple(sorted(back[card] for card in throw))
                row = np.array([bot.expected(cards, seat, throw)[name] for name in audit.TERMS])
                sign = 1.0 if seat == Seat.DEALER else -1.0
                assert np.isclose(row[0] + row[1] - row[2] + sign * row[3], value)


def test_the_two_seats_read_one_hand_the_same_way(got):
    """
    Every realised term is one quantity seen from two chairs, so the two readings must agree.

    The pone's show is the dealer's opponent show, the crib is one pile, and a pegging
    differential is the negative of itself from the other side. These are sums over the same 300
    hands, so the agreement is exact rather than close.
    """
    pone, dealer = got.paid[PONE], got.paid[DEALER]
    assert np.allclose(pone[0], -dealer[0])
    assert np.allclose(pone[1], dealer[2])
    assert np.allclose(pone[2], dealer[1])
    assert np.allclose(pone[3], dealer[3])
    assert np.allclose(pone[4], -dealer[4])


def test_each_row_combines_into_the_total_the_objective_says(got):
    """
    `total` is not tallied beside the terms, it is the terms under `discard.value_of`.

    Which means the residual on the total is the residuals on the parts, signed -- so a reader who
    finds a total out by a tenth of a point can always say which term it came from, and that is
    the whole reason the rows exist rather than one number.
    """
    for seat in (Seat.PONE, Seat.DEALER):
        sign = 1.0 if seat == Seat.DEALER else -1.0
        gap = got.gap(seat)
        assert np.isclose(gap[-1], gap[0] + gap[1] - gap[2] + sign * gap[3] + gap[4])


def test_a_deck_with_no_jack_pays_no_heels_and_the_row_stays(got):
    """
    `CRAMPED` has six ranks and so no jack at all, which makes the heels row identically zero on
    both sides -- the same shape as §4.3k's note that `MINI` does not move for the limit award.
    The row is still reported: a term that is zero because the deck cannot produce it is a fact
    about the deck, and dropping it would make the reduced sizes a different instrument.
    """
    assert CRAMPED.jack is None
    for slot in (PONE, DEALER):
        assert got.said[slot][4] == 0.0 and got.paid[slot][4] == 0.0


def test_the_cut_pays_the_dealer_two_and_the_model_claims_none():
    """
    **The declared gap** (§4.3j), on a deck that has a jack to cut.

    The model prices from the board the hand stands at *after* the cut, so his heels is outside
    its claim rather than something it got wrong, and the audit carries it as a row so that it
    comes back confirmed. Checked against the rules alone -- no solve, no policy -- because what
    is being pinned is that `_paid` reads the cut at all, which `pegs` does not report.
    """
    size = STANDARD
    jack = size.jack * size.suits
    hand = Hand(Deal(tuple(range(0, 6)), tuple(range(6, 12))), size, board=(0, 0))
    hand.discard(Seat.PONE, (0, 1))
    hand.discard(Seat.DEALER, (6, 7))
    hand.turn_starter(jack)

    got = audit._paid(hand)
    assert got[DEALER][4] == 2.0 and got[PONE][4] == -2.0
    assert got[DEALER][-1] == audit._combined(got[DEALER], Seat.DEALER)


def test_the_control_arm_is_flat(got):
    """
    **`own_show` is the control and it has to come out at zero** (the one statistical check).

    The model averages the cut over the cards the hero cannot see; the driver cuts from the ones
    nobody was dealt. Those are different conditionings of the same unconditional mean, so the
    residual is zero up to the sample -- and if it is not, what is wrong is the seating join, the
    orientation or the throw this audit matched, none of which the model would be to blame for.
    """
    for seat in (Seat.PONE, Seat.DEALER):
        gap, error = got.gap(seat)[1], got.error(seat)[1]
        assert abs(gap) < 4.0 * error, f'{seat.name} own_show off by {gap:+.4f} +/- {error:.4f}'


def test_two_samples_add(seats):
    """
    Held as sums so a longer audit is a continuation and a sharded one is the sum of its shards.

    Different seeds, because that is what a shard is here: unlike a sweep, an audit draws its own
    deals, so the shards are independent samples rather than slices of one.
    """
    first = audit.audited(seats[0], seats[1], CRAMPED, hands=40, seed=1)
    second = audit.audited(seats[0], seats[1], CRAMPED, hands=60, seed=2)
    both = first + second

    assert both.hands == 100
    for slot in (PONE, DEALER):
        assert np.allclose(both.said[slot], first.said[slot] + second.said[slot])
        assert np.allclose(both.square[slot], first.square[slot] + second.square[slot])


def test_adding_two_decks_is_refused():
    """A residual is in points of one game, and two games' points are not the same unit."""
    def empty(size):
        zero = {slot: np.zeros(len(audit.ROWS)) for slot in (PONE, DEALER)}
        return audit.Residuals(size, 1, dict(zero), dict(zero), dict(zero))

    with pytest.raises(ValueError, match='not the same deck'):
        empty(CRAMPED) + empty(MINI)


def test_a_rung_that_cannot_say_what_it_expected_is_refused(seats):
    """
    An audit is a comparison and half of it has to come from the rung.

    `bot/simple.py` plays perfectly well and has nothing to say about what it expected, so it is
    turned away at the door rather than scored against a prediction of zero -- which would report
    the model's whole value as its error.
    """
    with pytest.raises(TypeError, match='cannot be audited'):
        audit.audited(Greedy(), seats[1], CRAMPED, hands=4)


def test_the_table_names_every_row_and_both_seats(got):
    """A residual nobody can read is a residual nobody acts on."""
    printed = got.table()
    for name in audit.ROWS:
        assert name in printed
    assert 'pone' in printed and 'dealer' in printed
