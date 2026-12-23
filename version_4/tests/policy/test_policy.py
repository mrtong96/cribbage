"""
Policies (DESIGN.md §7.2, §11.1, §13.3).

Two properties carry most of the weight. **Values are exposed but never returned as a choice** —
§13.3 needs to know what each alternative was worth, and v3's bug was letting that accessor become
the move. And **nothing reaches a move except through the serving rule**, so a deterministic bot is
a cold one rather than a separate code path.
"""
import numpy as np
import pytest

from version_4.src.policy.policy import Bot, Policy, Unit, Valued, bot
from version_4.src.policy.serving import Greedy, Softmax, Uniform
from version_4.src.rules.cards import DEALT, hand
from version_4.src.rules.pegging import opening_state
from version_4.src.rules.seats import Seat

SIX = hand('5H 5S 5C 5D JH 4C')
PONE = hand('AH 2D 3S 8C')
DEALER = hand('9H TD QS 7C')


def ranked(_seat, _context, options, _memory=None):
    """A distinct value per option, so the ordering is unambiguous."""
    return np.arange(len(options), dtype=float)


def policy(discard_serving=None, play_serving=None, unit=Unit.HEURISTIC):
    return Policy('probe', unit, ranked, ranked,
                  discard_serving or Greedy(), play_serving or Greedy())


def rng(seed=0):
    return np.random.default_rng(seed)


# --- the two decisions --------------------------------------------------------------------------

def test_a_hand_offers_fifteen_throws():
    """C(6,2) — the discard's whole option set (§3.1)."""
    assert len(Policy.throws(SIX)) == 15
    assert len(set(Policy.throws(SIX))) == 15


def test_every_throw_is_two_of_the_six():
    for throw in Policy.throws(SIX):
        assert len(throw) == 2
        assert set(throw) <= set(SIX)


def test_discard_values_cover_every_option():
    values = policy().discard_values(Seat.DEALER, SIX)
    assert set(values) == set(Policy.throws(SIX))


def test_play_values_cover_exactly_the_legal_cards():
    state = opening_state(PONE, DEALER)
    values = policy().play_values(Seat.PONE, state)
    assert set(values) == set(state.legal_plays(Seat.PONE))


# --- values are numbers, choices are cards ------------------------------------------------------

def test_values_are_numbers_and_choices_are_cards():
    """
    The separation §13.3 asks for: an accessor that returns a move is an accessor that becomes one.
    """
    subject = policy()
    assert all(isinstance(v, float) for v in subject.discard_values(Seat.PONE, SIX).values())
    assert subject.discard(Seat.PONE, SIX, rng()) in Policy.throws(SIX)


def test_a_policy_satisfies_the_valued_protocol():
    assert isinstance(policy(), Valued)


def test_the_unit_is_carried_not_inferred():
    """§4.5: temperature is in the units of the values, so the unit has to travel with them."""
    assert policy(unit=Unit.WIN).unit is Unit.WIN
    assert Unit.POINTS.value == 'points'


# --- everything goes through the serving rule ---------------------------------------------------

def test_a_greedy_policy_takes_the_best_throw():
    subject = policy()
    values = subject.discard_values(Seat.PONE, SIX)
    best = max(values, key=values.get)
    assert all(subject.discard(Seat.PONE, SIX, rng(seed)) == best for seed in range(20))


def test_a_uniform_policy_reaches_every_throw():
    subject = policy(discard_serving=Uniform())
    seen = {subject.discard(Seat.PONE, SIX, rng(seed)) for seed in range(400)}
    assert seen == set(Policy.throws(SIX))


def test_temperature_changes_the_spread_of_actual_choices():
    """The serving rule is not merely stored — it reaches the move."""
    def spread(serving):
        subject = policy(discard_serving=serving)
        return len({subject.discard(Seat.PONE, SIX, rng(seed)) for seed in range(200)})

    assert spread(Greedy()) == 1
    assert spread(Softmax(1.0)) < spread(Softmax(50.0))


def test_the_same_seed_makes_the_same_choice():
    """§7.3.4's reproducibility, at the level a pair depends on."""
    subject = policy(discard_serving=Softmax(2.0))
    assert (subject.discard(Seat.PONE, SIX, rng(7))
            == subject.discard(Seat.PONE, SIX, rng(7)))


def test_a_forced_play_never_consumes_randomness():
    """
    With one legal card there is no decision, so the generator must not advance.

    Otherwise two bots on the same seed diverge purely from how many forced plays they happened to
    face, and a pair stops reproducing.
    """
    state = opening_state(PONE[:1], DEALER[:1])
    generator = rng(3)
    before = generator.bit_generator.state
    policy(play_serving=Uniform()).play(Seat.PONE, state, generator)
    assert generator.bit_generator.state == before


# --- bots ---------------------------------------------------------------------------------------

def test_a_bot_carries_its_own_generator():
    """
    §11.2.1 requires the same policy to appear twice on a ladder with independent randomness, which
    is only possible if the stream lives on the bot rather than the policy.
    """
    subject = policy(discard_serving=Uniform())
    first, second = bot(subject, 1), bot(subject, 2)
    assert isinstance(first, Bot) and first.policy is second.policy
    choices = ([first.discard(Seat.PONE, SIX) for _ in range(30)],
               [second.discard(Seat.PONE, SIX) for _ in range(30)])
    assert choices[0] != choices[1]


def test_a_bot_takes_its_name_from_its_policy():
    assert bot(policy(), 0).name == 'probe'


def test_two_bots_on_one_seed_agree():
    subject = policy(discard_serving=Softmax(3.0))
    assert (bot(subject, 11).discard(Seat.PONE, SIX)
            == bot(subject, 11).discard(Seat.PONE, SIX))


def test_a_deal_is_six_cards():
    assert DEALT == len(SIX) == 6
