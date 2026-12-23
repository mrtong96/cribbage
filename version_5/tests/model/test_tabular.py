"""
The trained pegging model (DESIGN.md §5.5, §5.8).

M8 is accepted on two things: **it trains**, and **its self-play throughput is measured rather than
assumed.** Training is the easy half to assert and the hard half to assert *meaningfully* -- a
trainer that runs and learns nothing passes any test that only checks it ran. So what is checked is
that the table grows, that coverage improves with budget, and that the values it produces are
directionally right on a position whose answer is known without a model.

The key gets more attention than the policy, because §9.1's lesson is that **the key is the model**:
a collision merges two information sets into one and nothing reports it, and a key that a served bot
computes differently from the trainer silently fails to look anything up (§6.1's 7.3%).
"""
import random
from itertools import combinations_with_replacement as cwr

import numpy as np
import pytest

from version_5.src.jit import dealing, play as kernel
from version_5.src.jit.ranking import binomials, graded_index, graded_offsets
from version_5.src.jit.sorting import insertion_sort
from version_5.src.model import tabular
from version_5.src.model.tabular import Tabular
from version_5.src.rules.play import Play
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import MINI, STANDARD
from version_5.src.state.player import PlayerState
from version_5.src.state.solver import SolverState


# --- the key -------------------------------------------------------------------------------------

def test_the_layout_fits_and_is_declared_once():
    """§6.6: a truncated key does not raise, it *collides* -- so the schema is checked here."""
    assert sum(tabular.WIDTHS.values()) <= 63
    assert set(tabular.LAYOUT) == set(tabular.WIDTHS)


def test_distinct_information_sets_get_distinct_keys():
    """
    The property §9.1 turns on. Two sets sharing a key are merged, their data is averaged, and
    nothing anywhere reports it.
    """
    series = np.array([3, 7, 1, 9, 4], dtype=np.int64)
    seen = {}
    for seat in (0, 1):
        for count in (0, 7, 15, 31):
            for holding in (0, 1, 559, 2379):
                for series_n in range(5):
                    for opponent in range(5):
                        for said_go in (0, 1):
                            word = int(tabular.key_of(seat, holding, count, series, series_n,
                                                      opponent, said_go))
                            spec = (seat, count, holding, tuple(series[max(0, series_n - 4):series_n]),
                                    opponent, said_go)
                            if word in seen:
                                assert seen[word] == spec, f'{spec} collided with {seen[word]}'
                            seen[word] = spec
    assert len(seen) > 1000


def test_a_key_stays_non_negative():
    """§6.6 keeps keys inside the non-negative int64 range so a table can index by them."""
    series = np.full(8, 12, dtype=np.int64)
    word = tabular.key_of(1, 2379, 31, series, 8, 4, 1)
    assert word > 0


def test_only_the_last_four_laid_cards_reach_the_key():
    """
    §5.5's abstraction, stated as a test because it is what bounds the key's size -- and the first
    thing to widen if coverage proves thin.
    """
    early = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    late = np.array([9, 9, 2, 3, 4, 5], dtype=np.int64)
    assert tabular.key_of(0, 5, 10, early, 6, 3, 0) == tabular.key_of(0, 5, 10, late, 6, 3, 0)
    differs = np.array([0, 1, 2, 3, 4, 6], dtype=np.int64)
    assert tabular.key_of(0, 5, 10, early, 6, 3, 0) != tabular.key_of(0, 5, 10, differs, 6, 3, 0)


# --- the graded index, which is what makes the key narrow -----------------------------------------

@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_the_graded_index_is_a_bijection_across_every_holding_size(size):
    """
    §6.8's finding applied where it works: a holding of *any* size is one dense number, so the field
    does not need the size stored beside it to be read back.
    """
    offsets = np.asarray(graded_offsets(size.ranks, size.kept))
    table = np.asarray(binomials(size.ranks + size.kept + 2, size.kept + 2))
    seen = set()
    for n in range(size.kept + 1):
        for hand in cwr(range(size.ranks), n):
            got = int(graded_index(np.array(hand or [0], dtype=np.int64), n, offsets, table))
            assert got not in seen, f'{hand} collided'
            seen.add(got)
    assert seen == set(range(int(offsets[size.kept + 1]))), 'dense, with no gaps'


def test_the_standard_holding_field_is_wide_enough():
    offsets = graded_offsets(STANDARD.ranks, STANDARD.kept)
    assert int(offsets[-1]) == 2380
    assert 2380 <= (1 << tabular.LAYOUT['holding'][1])


# --- the pieces that moved into jit ----------------------------------------------------------------

def test_insertion_sort_sorts_a_hand():
    for raw in ([3, 1, 2, 0], [0, 1, 2, 3], [3, 3, 1, 1], [5]):
        row = np.array(raw, dtype=np.int64)
        insertion_sort(row, len(raw))
        assert list(row) == sorted(raw)


def test_playable_ranks_returns_distinct_legal_ranks_only():
    """
    Two cards of one rank are one action: §3.2 reads no suit, so laying either reaches the same
    position, and splitting them would halve the data behind each.
    """
    rules = kernel.rules_of(STANDARD)
    out = np.zeros(8, dtype=np.int64)
    hand = np.array([0, 1, 8, 9], dtype=np.int64)         # two aces and two threes
    assert list(out[:kernel.playable_ranks(hand, 0, rules, out)]) == [0, 2]

    kings = np.array([48, 49, 50, 51], dtype=np.int64)    # all worth ten
    assert kernel.playable_ranks(kings, 25, rules, out) == 0, 'nothing fits under the limit'
    assert kernel.playable_ranks(kings, 21, rules, out) == 1


def test_playable_ranks_skips_cards_already_laid():
    rules = kernel.rules_of(STANDARD)
    out = np.zeros(8, dtype=np.int64)
    hand = np.array([kernel.EMPTY, 4, kernel.EMPTY, 20], dtype=np.int64)
    assert list(out[:kernel.playable_ranks(hand, 0, rules, out)]) == [1, 5]


def test_draw_softmax_is_greedy_at_zero_temperature():
    values = np.array([1.0, 5.0, 2.0], dtype=np.float64)
    buffer = np.zeros(3, dtype=np.float64)
    assert dealing.draw_softmax(values, 3, 0.0, buffer) == 1


def test_draw_softmax_matches_the_exact_softmax():
    """
    The sampler goes through `draw`, which scales by the last cumulative entry -- so the weights do
    not have to sum to one. Asserted because that contract is easy to misread and "fix".
    """
    values = np.array([0.0, 1.0, 2.0, 0.5], dtype=np.float64)
    buffer = np.zeros(4, dtype=np.float64)
    seen = np.zeros(4, dtype=np.int64)
    dealing.seed(11)
    for _ in range(200_000):
        seen[dealing.draw_softmax(values, 4, 1.0, buffer)] += 1
    expected = np.exp(values - values.max())
    expected /= expected.sum()
    assert np.allclose(seen / seen.sum(), expected, atol=0.005)


def test_draw_softmax_survives_values_that_would_overflow_exp():
    """Without subtracting the maximum this returns whichever index reached infinity first."""
    values = np.array([900.0, 901.0], dtype=np.float64)
    buffer = np.zeros(2, dtype=np.float64)
    dealing.seed(3)
    got = {dealing.draw_softmax(values, 2, 1.0, buffer) for _ in range(200)}
    assert got <= {0, 1} and 1 in got


# --- M8's first acceptance: it trains ---------------------------------------------------------------

def test_training_fills_the_table_and_improves_coverage():
    """
    A trainer that runs and learns nothing passes a test that only checks it ran. What is asserted
    is that the table grows and that the *unvisited* rate falls, which is the coverage half of
    §6.1's contract.
    """
    model = Tabular(MINI, capacity=1 << 16)
    first = model.train(2_000, seed=1)
    assert first.keys > 0 and first.decisions > 0
    second = model.train(20_000, seed=2)
    assert second.keys > first.keys, 'the table did not grow'
    assert second.miss < first.miss, 'coverage did not improve with budget'


def test_training_visits_every_decision_in_every_hand():
    model = Tabular(MINI, capacity=1 << 16)
    got = model.train(500, seed=4)
    assert got.decisions == 2 * MINI.kept * 500, 'every card laid is one decision'


def peg_differential(pone_policy, games, seed):
    """
    Play `games` pegging hands and return the pone's average point differential.

    Only the play -- no show, no crib -- because that is the whole of what this model decides. The
    dealer always plays uniformly at random, so the number is a measurement of the pone's policy
    against a fixed opponent rather than of a matchup that moves.
    """
    dealing.seed(seed)
    deck = dealing.fresh(MINI)
    cards = np.zeros((2, MINI.dealt), dtype=np.int64)
    rng = random.Random(seed)
    points = [0, 0]

    for _ in range(games):
        dealing.deal(deck, MINI.dealt, cards)
        play = Play(tuple(int(c) for c in cards[0][:MINI.kept]),
                    tuple(int(c) for c in cards[1][:MINI.kept]), MINI)
        while not play.done:
            state = SolverState.at_play(play, {s: 0 for s in SEAT_SLOTS}, 0,
                                        {Seat.PONE: (), Seat.DEALER: ()})
            view = state.asked()
            card = (pone_policy(view) if view.seat is Seat.PONE
                    else rng.choice(list(view.legal)))
            for award in play.lay(card):
                points[slot_of(award.seat)] += award.points
    return (points[0] - points[1]) / games


def test_training_actually_improves_play():
    """
    The assertion that a trainer which runs and learns nothing would fail. Rather than hand-building
    a key the sampler may never generate -- which makes the test skip, and a skipped test asserts
    nothing -- this measures the thing training is for: the same policy, before and after.

    The dealer is fixed and random on both sides, and the deals come from one seed, so the only
    difference between the two numbers is what the table learned.
    """
    model = Tabular(MINI, capacity=1 << 16)
    untrained = random.Random(0)
    before = peg_differential(lambda view: untrained.choice(list(view.legal)), 400, seed=21)

    model.train(60_000, seed=5, temperature=1.0)
    after = peg_differential(lambda view: model.act(view), 400, seed=21)

    assert after > before, (
        f'training did not improve the play: {before:+.3f} before, {after:+.3f} after')


def test_forgetting_empties_the_table_without_touching_it():
    model = Tabular(MINI, capacity=1 << 14)
    model.train(1_000, seed=6)
    assert model.stored > 0
    model.forget()
    assert model.stored == 0


# --- M8's second acceptance: the throughput is measured ---------------------------------------------

def test_a_run_reports_its_throughput_and_its_coverage():
    """
    §6.8: an optimization whose saving is not measured is a guess, and §6.1 requires a served model
    to say what fraction of decisions it answered. Both ride on the same report.
    """
    model = Tabular(MINI, capacity=1 << 16)
    got = model.train(5_000, seed=7)
    assert got.seconds > 0 and got.rate > 0
    assert 0.0 <= got.load <= 1.0
    assert 0.0 <= got.miss <= 1.0
    assert got.episodes == 5_000
    assert 'episodes' in repr(got) and 'unvisited' in repr(got)


def test_a_full_table_is_reported_rather_than_silently_dropping_keys():
    """A table that fills must say so: §6.1's coverage number is meaningless if keys vanish."""
    model = Tabular(STANDARD, capacity=16)
    got = model.train(2_000, seed=8)
    assert got.full > 0, 'a sixteen-slot table must overflow on the standard game'


# --- serving goes through the same key ---------------------------------------------------------------

def test_the_model_lays_a_legal_card():
    """
    §6.1: the served path and the trained path reach one `key_of`. version_4's opening head keyed the
    lay record sorted rather than in play order and silently failed to key 7.3% of decisions.
    """
    model = Tabular(MINI, capacity=1 << 16)
    model.train(5_000, seed=9)

    play = Play((0, 1), (8, 9), MINI)
    while not play.done:
        state = SolverState.at_play(play, {s: 0 for s in SEAT_SLOTS}, 5,
                                    {Seat.PONE: (), Seat.DEALER: ()})
        view = state.asked()
        card = model.act(view)
        assert card in view.legal, 'the model laid a card it may not lay'
        play.lay(card)


def test_serving_refuses_a_view_with_no_legal_card():

    model = Tabular(MINI, capacity=1 << 12)
    view = PlayerState(seat=Seat.PONE, held=(), thrown=(), starter=1, laid=(), gone=(),
                       total=0, opponent_cards=2, scores=(0, 0), size=MINI)
    with pytest.raises(ValueError, match='no legal card'):
        model.act(view)


# --- the audit's finding: one abstraction, not two ---------------------------------------------

def test_the_served_key_matches_the_key_the_trainer_would_have_stored():
    """
    **The highest-value invariant in this module**, and the one §6.1 records version_4 losing: its
    opening head keyed the lay record *sorted* rather than in play order and silently failed to key
    7.3% of in-window decisions, with nothing about the games looking wrong.

    A served bot that derives its holding or its action set differently from the trainer looks up
    another information set, or plays a different card for the same stored value. Neither raises.
    So this walks a real hand and, at every decision, builds the key the way `play_hand` does -- off
    the raw hand row -- and the way `act` does -- off a `PlayerState` -- and requires them equal.
    """
    model = Tabular(MINI, capacity=1 << 14)
    play = Play((0, 3, 7, 9), (11, 13, 15, 18), MINI)
    checked = 0

    while not play.done:
        seat = play.turn
        view = SolverState.at_play(play, {s: 0 for s in SEAT_SLOTS}, 5,
                                   {Seat.PONE: (), Seat.DEALER: ()}).asked()

        # the trainer's route: straight off the kernel's hand row
        row = play.hands[slot_of(seat)]
        ranks = np.zeros(MINI.kept, dtype=np.int64)
        n_held = kernel.held_ranks(row, MINI.suits, ranks)
        series = np.array(play.laid, dtype=np.int64) if play.laid else np.zeros(1, dtype=np.int64)
        trained = int(tabular.key_of(
            slot_of(seat), int(graded_index(ranks, n_held, model._offsets, model._binom)),
            play.total, series, len(play.laid),
            kernel.held_count(play.hands[slot_of(seat.other)]), 0))

        # the served route: through the projection a policy is actually handed
        served_row = np.full(MINI.kept, kernel.EMPTY, dtype=np.int64)
        for i, card in enumerate(view.held):
            served_row[i] = card
        insertion_sort(served_row, len(view.held))
        served_ranks = np.zeros(MINI.kept, dtype=np.int64)
        m_held = kernel.held_ranks(served_row, MINI.suits, served_ranks)
        served_series = (np.array(view.laid, dtype=np.int64) if view.laid
                         else np.zeros(1, dtype=np.int64))
        served = int(tabular.key_of(
            slot_of(view.seat),
            int(graded_index(served_ranks, m_held, model._offsets, model._binom)),
            view.total, served_series, len(view.laid), view.opponent_cards, 0))

        assert trained == served, (
            f'the trainer and the server disagree about this information set: '
            f'held {tuple(view.held)}, laid {view.laid}, total {view.total}')
        checked += 1
        play.lay(model.act(view))

    assert checked == 2 * MINI.kept, 'every decision in the hand was compared'


def test_held_ranks_and_held_count_read_a_row_with_holes():
    """A hand is played out in place, so every reader has to skip the gaps the same way."""
    row = np.array([0, kernel.EMPTY, 9, kernel.EMPTY], dtype=np.int64)
    out = np.zeros(4, dtype=np.int64)
    assert kernel.held_count(row) == 2
    assert list(out[:kernel.held_ranks(row, STANDARD.suits, out)]) == [0, 2]
    assert kernel.held_count(np.full(4, kernel.EMPTY, dtype=np.int64)) == 0


def test_restart_and_opening_agree_about_what_a_fresh_play_is():
    """
    §6.5: "the pone leads" was written twice -- in `opening`, which allocates, and in the trainer,
    which reuses its arrays. One of them would have been updated if the opening ever changed.
    """
    hands, series, state = kernel.opening((0, 1), (8, 9), MINI)
    reused_series = np.zeros(2 * MINI.kept, dtype=np.int64)
    reused_state = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
    reused_state[kernel.TOTAL] = 17            # dirty, as a reused buffer would be
    kernel.restart(reused_series, reused_state)
    assert list(reused_series) == list(series)
    assert list(reused_state) == list(state)


# --- the load guard ------------------------------------------------------------------------------

def test_the_table_never_fills_past_the_guard():
    """
    Linear probing has a cliff, not a slope: with no empty slot left, every miss probes the whole
    capacity before `find`'s bound stops it. Measured at 2^19 slots, throughput went from 515,561
    episodes a second at 90.9% load to **1,934 at 100%**. The guard is what keeps a miss at a few
    probes; it is not a tuning knob.
    """
    model = Tabular(MINI, capacity=1 << 12)
    for _ in range(6):
        got = model.train(20_000, seed=None)
        assert got.load <= tabular.MAX_LOAD + 1e-9, f'filled to {got.load:.1%}'


def test_running_out_of_room_is_reported_rather_than_silent():
    """
    §6.1's coverage contract: a table that quietly stops learning is worse than one that says it is
    out of room, because every number measured against it afterwards is a blend of what it knows and
    what it could not store.
    """
    model = Tabular(MINI, capacity=1 << 12)
    model.train(40_000, seed=None)
    got = model.train(20_000, seed=None)
    assert got.full > 0, 'a full table must report the keys it declined'
    assert got.load <= tabular.MAX_LOAD + 1e-9


def test_the_tracked_count_does_not_drift_from_the_table():
    """
    The guard consults a counter rather than rescanning, so the counter *is* the guard. If it drifted
    low the table would fill past the ceiling and the cliff above would come back.
    """
    model = Tabular(MINI, capacity=1 << 13)
    for _ in range(4):
        model.train(10_000, seed=None)
        assert model.live == model.stored, f'tracked {model.live}, actual {model.stored}'
    model.forget()
    assert model.live == model.stored == 0
