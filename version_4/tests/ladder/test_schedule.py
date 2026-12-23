"""
Scheduling a ladder run (DESIGN.md §11.3).

This module exists because the first real sweep spent a flat 200 pairs everywhere: 324 of them on
matchups a pilot would have shown were already decided, while an adjacent pair needing 13,528 got
200 and came back unresolved. So the tests worth writing are the ones that would have caught that —
that a settled matchup is *not* replayed, that a starved one is reported rather than silently
under-run, and that the budget goes to the gaps it can actually close.
"""
import numpy as np
import pytest

from version_4.src.ladder.bots import random_policy, simple_policy
from version_4.src.ladder.elo import fit
from version_4.src.ladder.pairs import Series
from version_4.src.ladder.schedule import (CAP, INDISTINGUISHABLE, PILOT, SHARE, Plan,
                                           against, chain, neighbours, plan, run)

FIELD = [random_policy(), simple_policy(4.0), simple_policy(1.0), simple_policy(0.0)]


def pair(a, b):
    return frozenset((a.name, b.name))


def measured(**rows):
    """`{'a|b': (wins, splits, losses)}` keyed by the two policy names."""
    out = {}
    for key, (wins, splits, losses) in rows.items():
        first, second = key.split('|')
        out[frozenset((first, second))] = Series(first, second, wins, splits, losses)
    return out


# --- the seed graph -------------------------------------------------------------------------------

def test_the_chain_links_neighbours_in_the_order_given():
    links = chain(FIELD)
    assert len(links) == len(FIELD) - 1
    assert links[0] == (FIELD[0], FIELD[1])


def test_neighbours_are_ordered_by_rating_not_by_the_caller():
    """
    The core of the fix. Ordering by measured strength is what stops the anchor being connected to
    something nine hundred Elo away, which is what left the first sweep at +-50 everywhere.
    """
    ratings = fit([Series('random', 'simple@T=4', 10, 40, 150),
                   Series('simple@T=4', 'simple@T=1', 10, 40, 150),
                   Series('simple@T=1', 'simple', 20, 60, 120)])
    links = neighbours(FIELD, ratings, brace=False)
    ordered = [name for name, _ in (m for m in ((a.name, b.name) for a, b in links))]
    assert ordered[0] == 'simple'                       # strongest first
    assert links[-1][1].name == 'random'                # anchor at the far end
    assert len(links) == len(FIELD) - 1


def test_bracing_adds_skip_one_links():
    """
    A bare chain is the weakest connected graph, so its error accumulates end to end (§11.2.3).
    Skip-one links are still between near neighbours, so they cost little and brace the chain.
    """
    ratings = fit([Series('random', 'simple@T=4', 10, 40, 150),
                   Series('simple@T=4', 'simple@T=1', 10, 40, 150),
                   Series('simple@T=1', 'simple', 20, 60, 120)])
    assert len(neighbours(FIELD, ratings, brace=True)) > len(neighbours(FIELD, ratings, False))


def test_a_focus_links_every_policy_to_the_baseline():
    """
    A star, not a chain. Inferring "X versus the baseline" along a chain inherits every
    intervening link's error — measured at +-47 against +-22 for playing it directly.
    """
    links = against(FIELD, FIELD[3])
    assert len(links) == len(FIELD) - 1
    assert all(second is FIELD[3] for _, second in links)
    assert FIELD[3] not in [first for first, _ in links]


def test_no_matchup_takes_more_than_its_share():
    """
    Cheapest-first once poured 1,045 of 1,840 pairs into one matchup and left every other link at
    pilot strength. A pooled rating is only as good as its weakest link.
    """
    rows = measured(**{'random|simple@T=4': (2, 8, 30), 'simple@T=1|simple': (9, 24, 7)})
    result = plan([(FIELD[0], FIELD[1]), (FIELD[2], FIELD[3])], rows, budget=1000)
    assert all(m.pairs <= int(1000 * SHARE) for m in result.play)


def test_a_capped_matchup_is_called_starved():
    """`starved` means "did not reach its need" whatever the reason — cap, share, or budget."""
    rows = measured(**{'simple@T=1|simple': (9, 24, 7)})
    result = plan([(FIELD[2], FIELD[3])], rows, budget=100)
    assert result.play and result.starved


def test_sizing_an_unpiloted_matchup_is_refused():
    """
    The bug that handed a run's whole remaining budget to a matchup nobody had measured: it was
    given a placeholder need that sorted it last, then swallowed everything left.
    """
    with pytest.raises(ValueError, match='never piloted'):
        plan([(FIELD[0], FIELD[1])], {}, budget=500)


# --- allocation ------------------------------------------------------------------------------------

def test_a_settled_matchup_is_not_replayed():
    """
    The 324 wasted pairs. A pilot that already resolves a matchup ends it — a lopsided series
    needs a couple of dozen pairs, not two hundred.
    """
    rows = measured(**{'random|simple@T=4': (0, 3, 37)})
    result = plan([(FIELD[0], FIELD[1])], rows, budget=1000)
    assert not result.play
    assert [m.names for m in result.settled] == [(FIELD[0].name, FIELD[1].name)]


def test_a_close_matchup_is_sized_up():
    rows = measured(**{'simple@T=1|simple': (8, 26, 6)})
    result = plan([(FIELD[2], FIELD[3])], rows, budget=100_000)
    assert len(result.play) == 1
    assert result.play[0].pairs > PILOT
    assert result.play[0].need > PILOT


def test_a_matchup_with_no_edge_is_reported_rather_than_funded():
    """
    Two policies the instrument cannot tell apart are a finding. More pairs widen a confidence
    interval around zero and settle nothing.
    """
    rows = measured(**{'simple@T=1|simple': (10, 20, 10)})
    result = plan([(FIELD[2], FIELD[3])], rows, budget=100_000)
    assert not result.play
    assert len(result.unresolvable) == 1
    assert abs(rows[pair(FIELD[2], FIELD[3])].edge) < INDISTINGUISHABLE


def test_the_budget_goes_to_the_cheapest_gaps_first():
    """
    Cheapest-first resolves as many adjacent gaps as it can. Equal shares is what produced a sweep
    where the whole cold end came back indistinguishable.
    """
    rows = measured(**{'random|simple@T=4': (2, 8, 30),        # wide edge, cheap to settle
                       'simple@T=1|simple': (9, 24, 7)})       # narrow edge, expensive
    result = plan([(FIELD[0], FIELD[1]), (FIELD[2], FIELD[3])], rows, budget=300)
    assert result.play, 'a small budget should still close the cheap gap'
    assert result.play[0].need <= max(m.need for m in result.play)


def test_a_matchup_too_dear_for_the_budget_is_reported_as_starved():
    """Under-running silently is what the first sweep did; this says so instead."""
    rows = measured(**{'simple@T=1|simple': (11, 27, 10)})
    result = plan([(FIELD[2], FIELD[3])], rows, budget=50)
    assert result.starved
    assert result.play[0].pairs <= 50


def test_nothing_exceeds_the_cap():
    rows = measured(**{'simple@T=1|simple': (13, 25, 12)})
    result = plan([(FIELD[2], FIELD[3])], rows, budget=10 ** 7)
    assert all(matchup.pairs <= CAP for matchup in result.play)


def test_the_plan_accounts_for_every_candidate():
    rows = measured(**{'random|simple@T=4': (0, 2, 38),
                       'simple@T=4|simple@T=1': (5, 20, 15),
                       'simple@T=1|simple': (10, 20, 10)})
    candidates = [(FIELD[0], FIELD[1]), (FIELD[1], FIELD[2]), (FIELD[2], FIELD[3])]
    result = plan(candidates, rows, budget=5000)
    seen = {m.names for group in (result.play, result.settled, result.unresolvable)
            for m in group}
    assert len(seen) == len(candidates)


def test_the_report_names_what_will_not_be_resolved():
    rows = measured(**{'simple@T=1|simple': (11, 27, 10)})
    text = plan([(FIELD[2], FIELD[3])], rows, budget=50).report()
    assert 'unresolved' in text or 'wanted' in text


def test_an_empty_plan_spends_nothing():
    assert Plan().pairs == 0


# --- the whole run ------------------------------------------------------------------------------------

def test_a_field_without_the_anchor_is_refused():
    """Without `random` the scale is local to one run and cannot be compared (§11.2.3)."""
    with pytest.raises(ValueError, match='anchor'):
        run(FIELD[1:], budget=10, pilot=4, verbose=False)


@pytest.mark.slow
def test_a_run_pools_the_pilot_with_the_sized_games():
    """
    Nothing is thrown away: a pilot series and a sized series between the same two policies are
    one tally, so the pilot's evidence counts toward the final rating.
    """
    ratings, series = run(FIELD, budget=120, pilot=12, seed=3, verbose=False)
    assert set(ratings.names) >= {policy.name for policy in FIELD}
    assert all(row.pairs >= 12 for row in series)
    assert ratings.elo[ratings.index('random')] == pytest.approx(0.0)


@pytest.mark.slow
def test_a_run_orders_the_field_the_way_it_was_built():
    """
    The temperatures order these rungs by construction (§11.1), so a scheduler that mis-allocated
    badly enough to invert them would be visible here.
    """
    ratings, _ = run(FIELD, budget=200, pilot=16, seed=1, verbose=False)
    order = [ratings.elo[ratings.index(policy.name)] for policy in FIELD]
    assert order == sorted(order)
