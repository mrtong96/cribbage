"""
The rungs (DESIGN.md §11.1, §18.1).

M3 needs **bots, not good bots** — the field's job is to be cheap and *ordered by construction*, so
that any inversion the ladder reports is the ladder's fault rather than a discovery. These tests
check the construction, not the cribbage: that the temperatures really do order the field, and that
every rung is a legal, playable policy.
"""
import numpy as np
import pytest

from version_4.src.ladder.bots import (ladder_policies, random_policy, solved_pegging_policy,
                                       roster, simple_policy)
from version_4.src.policy.policy import Policy, Unit
from version_4.src.policy.serving import Greedy
from version_4.src.rules.cards import hand
from version_4.src.rules.pegging import PlayState, opening_state
from version_4.src.rules.seats import Seat

PONE = hand('AH 2D 3S 8C')
DEALER = hand('9H TD QS 7C')
SIX = hand('5H 5S JD 4C 9H KS')


def rng(seed=0):
    return np.random.default_rng(seed)


# --- the field ----------------------------------------------------------------------------------

def test_the_ladder_has_distinct_named_rungs():
    field = ladder_policies()
    assert len(field) == len({p.name for p in field}) == 4
    assert 'random' in {p.name for p in field}


def test_the_ladder_is_ordered_by_temperature():
    """
    Cold to hot, with random at the far end.

    The ordering has to be knowable in advance for the field to calibrate anything (§11.3).
    """
    assert [p.name for p in ladder_policies()] == [
        'random', 'simple@T=4', 'simple@T=1', 'simple']


def test_every_rung_declares_its_unit():
    assert all(p.unit is Unit.HEURISTIC for p in ladder_policies())


def test_a_greedy_bot_is_a_cold_one_not_a_special_case():
    """§11.1: temperature zero *is* determinism, so there is no separate argmax path."""
    assert isinstance(simple_policy(0.0).play_serving, Greedy)


def test_temperature_appears_in_the_name():
    """A rung whose name hides its temperature is a rung nobody can read off a results table."""
    assert simple_policy(2.5).name == 'simple@T=2.5'
    assert simple_policy(0.0).name == 'simple'


# --- every rung actually plays ------------------------------------------------------------------

@pytest.mark.parametrize('policy', ladder_policies(), ids=lambda p: p.name)
def test_a_rung_makes_legal_choices(policy):
    state = opening_state(PONE, DEALER)
    assert policy.play(Seat.PONE, state, rng()) in state.legal_plays(Seat.PONE)
    assert policy.discard(Seat.DEALER, SIX, rng()) in Policy.throws(SIX)


@pytest.mark.parametrize('policy', ladder_policies(), ids=lambda p: p.name)
def test_a_rung_values_every_option(policy):
    values = policy.discard_values(Seat.PONE, SIX)
    assert len(values) == 15
    assert all(np.isfinite(v) for v in values.values())


# --- the value functions ------------------------------------------------------------------------

def test_random_has_no_opinion():
    """The control: flat values, so any margin over it is entirely the other policy's."""
    values = random_policy().discard_values(Seat.PONE, SIX)
    assert len(set(values.values())) == 1


def test_the_simple_bot_prefers_a_scoring_lay():
    """
    One ply, but it does have to see the points in front of it.

    Mid-play rather than on the lead: from an empty pile nothing scores, so an opening state cannot
    distinguish a bot that reads the count from one that does not.
    """
    state = PlayState(hands={Seat.PONE: hand('5H 9D'), Seat.DEALER: hand('2C')},
                      series=hand('TD'), total=10,
                      turn=Seat.PONE, last_player=Seat.DEALER)
    values = simple_policy().play_values(Seat.PONE, state)
    assert values[hand('5H')[0]] == 2.0                  # fifteen
    assert values[hand('5H')[0]] > values[hand('9D')[0]]


def test_the_simple_bot_avoids_leaving_a_fifteen():
    """
    The one beginner's rule the rung encodes: leaving the opponent a ten-card fifteen is a gift.

    With nothing else to separate them, the card that leaves a total of five must rate worst.
    """
    state = opening_state(hand('5H 3D 4C'), hand('TD 9C 8S'))
    values = simple_policy().play_values(Seat.PONE, state)
    assert values[hand('5H')[0]] == min(values.values())


def test_the_simple_bot_keeps_a_good_hand():
    """Crib-blind, but it should still keep the fifteens over the junk."""
    six = hand('5H 5S JD 4C 2H 8S')
    values = simple_policy().discard_values(Seat.PONE, six)
    best = max(values, key=values.get)
    assert set(best) == set(hand('2H 8S'))


def test_the_crib_is_ignored_on_purpose():
    """
    §8.2.3's lever, deliberately left on the table.

    The rung throws the same cards whichever crib they land in — a real weakness, and one worth
    keeping so a later model has something visible to beat.
    """
    policy = simple_policy()
    assert (policy.discard_values(Seat.PONE, SIX)
            == policy.discard_values(Seat.DEALER, SIX))


# --- the reference field (§9.2.3) ---------------------------------------------------------------

def test_the_roster_orders_the_field_weakest_first():
    """
    Uniform play, the heuristic rungs, then stage 1 — the trained rung is checked separately
    because loading it costs a stage-1 solve.
    """
    field = roster(trained=False)
    assert [policy.name for policy in field] == [
        'random', 'simple@T=4', 'simple@T=1', 'simple', 'solved+simple']
    assert len(set(policy.name for policy in field)) == len(field)


@pytest.mark.slow
def test_the_roster_tops_out_with_the_discard_experiments():
    """
    Anything new is measured against this field rather than against whatever was convenient
    (§9.2.3), so the strongest models the project has need to be in it.

    The top five rungs are two crossed experiments. Three share a pegging model and differ only in
    what the discard optimises (§8.1.3); the last two hold the discard of the rung above them and
    replace plies 1-4 with a solve (§18.5). Their order on the ladder is the result, so the order
    they are *listed* in has to match.
    """
    field = roster()
    assert len(field) == 10
    assert [name in policy.name for name, policy in
            zip(('solved+pegging', 'pegging-aware', 'late-win-rate-12', 'solved-opening@',
                 'solved-opening+late-win-rate-12'), field[-5:])] == [True] * 5


@pytest.mark.slow
def test_the_roster_can_stop_at_the_trained_rung():
    """The experiments are opt-out, so a run that only wants the historical field still gets it."""
    field = roster(experiments=False)
    assert len(field) == 6
    assert 'solved+pegging' in field[-1].name


def test_the_roster_keeps_the_anchor():
    """Without `random` a run's ratings are local to it and comparable with nothing (§11.2.3)."""
    assert any(policy.name == 'random' for policy in roster(trained=False))


def test_the_roster_degrades_without_the_trained_artifact():
    """
    A missing model file should cost the top rung, not the run. Calibration (§11.3) needs the
    heuristic ladder and nothing else.
    """
    field = roster(trained=False)
    assert all('solved+pegging' not in policy.name for policy in field)
    assert len(field) == 5


@pytest.mark.slow
def test_the_trained_rung_is_served_cold():
    """
    §11.1: the sweep put the trained-as-served temperature 213 +- 31 Elo behind greedy, so the
    fixed rung is the cold one. Served warm it would silently weaken every future comparison.
    """
    policy = solved_pegging_policy()
    assert isinstance(policy.play_serving, Greedy)
    assert policy.unit is Unit.POINTS


@pytest.mark.slow
def test_the_trained_rung_plays_legally():
    state = opening_state(PONE, DEALER)
    policy = solved_pegging_policy()
    assert policy.play(Seat.PONE, state, rng(), {}) in state.legal_plays(Seat.PONE)
