"""
The serving rule, which is the only path from a price to a move (DESIGN.md §4.6, §9.1, §12.3).

**What is being defended is a structural claim, not an arithmetic one.** §9.1's rule is that every
bot plays a mixed strategy and a deterministic bot is the degenerate case -- "there is no second
path to a move" -- and that is what made version_3's argmax bug impossible to write. A test that
only checked the distribution came out right would pass against a `choose` that quietly took its
own argmax and never consulted it, which is precisely the defect. So the central test here
overrides the serving rule and insists the move follows it.

The rest is the arithmetic the rule owes: all the mass on the best actions when sharp, a tie split
rather than broken, the dealer reading the pone's differential from the other end, and a stream
that replays.
"""
import collections

import numpy as np
import pytest

from version_6.src.bot.serving import SHARP, Bot, pone_side
from version_6.src.rules import cards
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import STANDARD
from version_6.src.state.solver import SolverState


class Priced(Bot):
    """A bot that was told what everything is worth, so the serving rule is what is under test."""

    __slots__ = ('priced',)

    def __init__(self, priced: dict, **rest):
        super().__init__('priced', **rest)
        self.priced = priced

    def throws(self, state) -> dict:
        return dict(self.priced)

    def lays(self, state) -> dict:
        return dict(self.priced)


def at_the_lead(seat=Seat.PONE):
    """A real `PlayerState`, because a fiction would be a second statement of what a seat sees."""
    return SolverState.at_play(STANDARD, cards.hand('5C 6C 7C 8C', STANDARD),
                               cards.hand('TD 2D 3D 4D', STANDARD),
                               cards.parse('9H', STANDARD)).project(seat)


def test_the_move_comes_through_the_serving_rule_and_not_around_it():
    """
    §9.1's structural claim: there is no second path to a move.

    The values say one action is far and away the best; the serving rule is overridden to put all
    the mass somewhere else. A `choose` that consulted the values directly returns the first, and
    the only correct answer is the second. This is the test an argmax bug cannot survive.
    """
    class Contrary(Priced):
        __slots__ = ()

        def serve(self, values, state):
            return {min(values): 1.0}

    bot = Contrary({7: 100.0, 3: 0.0, 1: -5.0})
    state = at_the_lead()
    assert max(bot.values(state), key=bot.values(state).get) == 7, 'the values prefer 7'
    assert {bot.choose(state) for _ in range(20)} == {1}, 'and the rule served 1 regardless'


def test_a_sharp_bot_puts_every_bit_of_its_mass_on_the_best_action():
    """The degenerate case §9.1 names: one best action is a point mass, through the same rule."""
    bot = Priced({2: 1.0, 5: 4.0, 9: -2.0})
    got = bot.serve(bot.values(at_the_lead()), at_the_lead())
    assert got[5] == pytest.approx(1.0)
    assert got[2] == got[9] == pytest.approx(0.0)
    assert {bot.choose(at_the_lead()) for _ in range(20)} == {5}


def test_the_dealer_reads_the_same_values_from_the_other_end():
    """
    §4.2's one orientation, where it is load-bearing.

    The values are the pone's differential whatever seat is asking, so the dealer's best action is
    the *lowest* number. A bot that oriented its values to whoever asked would hand the dealer the
    pone's best card, and nothing about the hand would look wrong while it happened.
    """
    bot = Priced({2: 1.0, 5: 4.0, 9: -2.0})
    assert bot.serve(bot.values(at_the_lead(Seat.DEALER)), at_the_lead(Seat.DEALER))[9] == \
        pytest.approx(1.0)
    assert pone_side(3.0, Seat.PONE) == 3.0 and pone_side(3.0, Seat.DEALER) == -3.0


def test_a_tie_is_split_rather_than_broken():
    """
    Two actions priced alike are played alike. A sharp rule that fell back on the first key would
    make a bot's play depend on dictionary order, which is a strategy nobody chose.
    """
    bot = Priced({2: 4.0, 5: 4.0, 9: 1.0}, seed=1)
    got = bot.serve(bot.values(at_the_lead()), at_the_lead())
    assert got[2] == got[5] == pytest.approx(0.5) and got[9] == pytest.approx(0.0)
    seen = collections.Counter(bot.choose(at_the_lead()) for _ in range(400))
    assert set(seen) == {2, 5} and 150 < seen[2] < 250


@pytest.mark.parametrize('temperature', [0.5, 2.0])
def test_a_mixed_bot_plays_what_it_served(temperature):
    """
    The distribution is not decoration: what `serve` reports is what `choose` draws from.

    Checked as frequencies rather than as a claim about softmax, because the question is whether
    the two halves agree and not whether the exponential is right -- `jit/sampling.py` owns that.
    """
    bot = Priced({2: 1.0, 5: 2.0, 9: 0.0}, seed=7, temperature=temperature)
    state = at_the_lead()
    want = bot.serve(bot.values(state), state)
    assert sum(want.values()) == pytest.approx(1.0) and all(one > 0 for one in want.values())

    draws = 4000
    seen = collections.Counter(bot.choose(state) for _ in range(draws))
    for action, share in want.items():
        assert abs(seen[action] / draws - share) < 0.04, f'{action}: {seen[action] / draws} vs {share}'


def test_a_stream_replays_from_its_seed_and_two_seeds_part():
    """
    §9.2's pair reseeds its bots rather than rebuilding them, so a seed has to be the whole of
    what decides what follows.
    """
    state = at_the_lead()
    bot = Priced({2: 1.0, 5: 1.0, 9: 1.0}, seed=4, temperature=1.0)
    first = [bot.choose(state) for _ in range(40)]
    bot.reseed(4)
    assert [bot.choose(state) for _ in range(40)] == first
    bot.reseed(5)
    assert [bot.choose(state) for _ in range(40)] != first


def test_a_seat_with_nothing_priced_is_an_error_rather_than_a_silent_pass():
    """A bot that priced no action cannot be served one, and guessing would hide the cause."""
    with pytest.raises(ValueError, match='nothing priced'):
        Priced({}).choose(at_the_lead())


def test_a_bot_that_answers_only_one_of_the_two_questions_cannot_be_built():
    """
    §4.5's preference, applied to the protocol: the contract fails at construction.

    A half-written bot that raised when first asked to discard would fail partway through a hand,
    a long way from the class that forgot the method and possibly a long way into a ladder run.
    """
    class Halfway(Bot):
        __slots__ = ()

        def lays(self, state) -> dict:
            return {1: 0.0}

    with pytest.raises(TypeError, match='abstract'):
        Halfway('half')


def test_values_asks_the_right_half_of_the_hand():
    """
    The dispatch, which exists once so that no bot restates it. Before the starter the question is
    a throw and after it a lay, which is the test `state/solver.asked` makes.
    """
    class Split(Bot):
        __slots__ = ()

        def throws(self, state) -> dict:
            return {'throw': 0.0}

        def lays(self, state) -> dict:
            return {'lay': 0.0}

    bot = Split('split')
    before = SolverState.at_discard(STANDARD, cards.hand('5C 6C 7C 8C 9C TC', STANDARD),
                                    cards.hand('5D 6D 7D 8D 9D TD', STANDARD)).project(Seat.PONE)
    assert tuple(bot.values(before)) == ('throw',)
    assert tuple(bot.values(at_the_lead())) == ('lay',)


def test_the_served_distribution_is_a_distribution():
    """Non-negative and summing to one, at both temperatures and for both seats."""
    bot = Priced({2: 1.0, 5: 4.0, 9: -2.0})
    for temperature in (SHARP, 1.5):
        bot.temperature = temperature
        for seat in (Seat.PONE, Seat.DEALER):
            state = at_the_lead(seat)
            got = np.array(list(bot.serve(bot.values(state), state).values()))
            assert (got >= 0).all() and got.sum() == pytest.approx(1.0)
