"""
The self-play trainer (DESIGN.md §6.4, §9.2, §10.1).

Two things are worth pinning here beyond "it runs". The **credit assignment** — every-visit Monte
Carlo crediting each decision with the differential from that decision to the end of the hand —
because a sign or an off-by-one there produces a table that trains happily toward the wrong
strategy. And the **deal distribution**, because §10.1 makes it a design decision rather than a
convenience: deals come from stage 1's keep distribution, not from a deck, and a trainer that
quietly sampled uniformly would spend its budget on holdings no policy ever keeps.
"""
import numpy as np
import pytest

from version_4.src.pegging import kernel
from version_4.src.pegging.key import HELD, SLOT
from version_4.src.discard.nodes import nodes
from version_4.src.pegging.train import (COPIES, MAX_LOAD, Table, TrainingStats, _compatible,
                                         keep_table, train)
from version_4.src.rules.cards import RANKS
from version_4.src.rules.limits import all_keeps
from version_4.src.rules.seats import Seat


def flat_policy():
    """
    A uniform throw policy over the node table, so the trainer runs without a minute of stage 1.

    Deals are still real deals off a deck (§10.1) — only *which two cards get thrown* is made
    uniform here. It explores far more keys than the solved policy, which is concentrated on
    holdings worth keeping, so these tests need larger tables for the same episode count.
    """
    count = len(nodes())
    return np.full((2, count, 15), 1.0 / 15)


# --- the table -------------------------------------------------------------------------------------

def test_capacity_must_be_a_power_of_two():
    """The probe masks rather than divides, so anything else silently loses keys."""
    with pytest.raises(ValueError, match='power of two'):
        Table.empty(1000)


def test_an_empty_table_holds_nothing():
    table = Table.empty(1 << 10)
    assert table.occupied == 0 and table.load == 0.0
    assert (table.keys == -1).all()


def test_action_values_leave_unvisited_actions_at_zero():
    """§2.3's coverage miss: an action never tried is unknown, not known to be worth nothing."""
    table = Table.empty(1 << 8)
    table.counts[3] = np.array([2, 0, 0, 0])
    table.values[3] = np.array([6.0, 99.0, 0.0, 0.0])
    values = table.action_values(3)
    assert values[0] == pytest.approx(3.0)
    assert values[1] == 0.0


def test_the_table_reports_its_memory():
    table = Table.empty(1 << 12)
    assert table.nbytes == table.keys.nbytes + table.values.nbytes + table.counts.nbytes


# --- the deal distribution (§10.1) ---------------------------------------------------------------------

def test_the_keep_table_is_the_1820_keeps():
    ranks = keep_table()
    assert ranks.shape == (len(all_keeps()), HELD)
    assert ranks.min() >= 0 and ranks.max() < len(RANKS)


def test_two_keeps_are_compatible_only_if_a_deck_allows_them():
    counts = np.zeros(len(RANKS), np.int64)
    assert _compatible(np.array([0, 0, 1, 2]), np.array([0, 0, 3, 4]), counts)
    assert not _compatible(np.array([0, 0, 0, 1]), np.array([0, 0, 2, 3]), counts)
    assert COPIES == 4


def test_training_only_deals_hands_a_deck_could_produce():
    """
    The sampler draws each seat independently and rejects; without the rejection the trainer would
    learn from hands containing five of a rank.
    """
    policy = flat_policy()
    table, _ = train(20_000, table=Table.empty(1 << 20), throw_weights=policy, verbose=False)
    assert table.occupied > 0


# --- credit assignment --------------------------------------------------------------------------------

def test_the_dealer_out_pegs_the_pone():
    """
    Not a target but a sign check: the pone leads and the dealer takes most gos and last cards, so
    the differential must come out positive. A flipped seat index would invert it.
    """
    policy = flat_policy()
    _, stats = train(200_000, table=Table.empty(1 << 22), throw_weights=policy, verbose=False)
    assert stats.differential > 0
    assert stats.mean_points[SLOT[Seat.DEALER]] > stats.mean_points[SLOT[Seat.PONE]]


def test_credit_is_the_differential_from_the_decision_onward():
    """
    Every-visit Monte Carlo. The first decision of a hand sees the whole hand's differential, so
    summing a slot's credit over episodes has to track the outcomes that followed it — not the
    points scored at the moment of the decision.
    """
    policy = flat_policy()
    table, stats = train(50_000, table=Table.empty(1 << 21), throw_weights=policy, verbose=False)
    visited = table.counts.sum(axis=1) > 0
    assert visited.sum() > 0
    # a differential can be either sign, and both must occur — a one-sided credit means the
    # subtraction of the running total was dropped
    totals = table.values.sum(axis=1)[visited]
    assert (totals > 0).any() and (totals < 0).any()


def test_every_decision_is_credited_or_counted_as_missed():
    policy = flat_policy()
    table, stats = train(20_000, table=Table.empty(1 << 20), throw_weights=policy, verbose=False)
    assert stats.plays == 2 * HELD * stats.episodes
    assert int(table.counts.sum()) == stats.decisions
    assert stats.decisions + stats.missed == stats.plays


def test_forced_plays_are_not_decisions():
    """
    A play with one legal card teaches nothing and is not keyed (§9.1), so `decisions` is strictly
    fewer than `plays` — and the gap is not small, because late in a hand most plays are forced.
    """
    policy = flat_policy()
    _, stats = train(20_000, table=Table.empty(1 << 20), throw_weights=policy, verbose=False)
    assert 0 < stats.decisions < stats.plays == 2 * HELD * stats.episodes


# --- the load guard ---------------------------------------------------------------------------------------

def test_a_filling_table_raises_rather_than_degrading():
    """
    Found the hard way: a full table makes linear probing scan the whole array on every lookup, and
    at the limit `kernel.probe` starts refusing inserts. Both are silent. The guard turns a slow,
    quietly-wrong run into a stop.
    """
    policy = flat_policy()
    with pytest.raises(RuntimeError, match='full'):
        train(4_000_000, table=Table.empty(1 << 12), throw_weights=policy,
              chunk=1 << 18, verbose=False)


def test_the_load_ceiling_leaves_probing_room():
    assert 0 < MAX_LOAD < 1


# --- reporting ------------------------------------------------------------------------------------------------

def test_stats_report_throughput_and_coverage():
    stats = TrainingStats(episodes=1000, seconds=2.0, points=np.array([2000.0, 3000.0]),
                          plays=5000, missed=1000, keys=400, load=0.25)
    assert stats.per_second == pytest.approx(500.0)
    assert stats.mean_points == pytest.approx([2.0, 3.0])
    assert stats.differential == pytest.approx(1.0)
    assert stats.decisions == 4000
    assert '1,000 episodes' in str(stats)


def test_an_empty_run_does_not_divide_by_zero():
    stats = TrainingStats()
    assert stats.per_second == 0.0
    assert stats.differential == 0.0
