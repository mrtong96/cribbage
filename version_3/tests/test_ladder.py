"""
§11's mirrored-deal ladder harness (milestone 9).

The harness has one job — measure which of two bots plays better — and two ways to get it
silently wrong, both of which happened while building it:

  * putting the contender in the dealer's seat in *both* orientations, which hands it the crib
    every hand and turns a skill margin into the dealer's advantage;
  * reporting a per-seat margin that is mostly the dealer's advantage rather than skill.

So the tests are mostly guards rather than assertions about cribbage: a bot against itself must
come out level, and a bot against a strictly worse one must not.
"""
from collections import defaultdict

import numpy as np
import pytest

from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.baselines import bots
from version_3.src.game import driver, match
from version_3.src.game import log as log_module


def random_bot(name: str, seed: int) -> bots.Bot:
    rng = np.random.default_rng(seed)
    return bots.Bot(name, bots.RandomDiscard(rng), bots.RandomPeg(rng))


def heuristic_bot(name: str, seed: int) -> bots.Bot:
    return bots.Bot(name, bots.RandomDiscard(np.random.default_rng(seed)), bots.heuristic_peg())


DEALS = 2500


def test_a_bot_against_itself_is_level():
    """
    The guard that catches a seat/role mix-up.

    Mirroring means each side holds the dealer's seat exactly once per deal, so two identical
    strategies must come out level. If the contender were placed in the dealer's chair in both
    orientations the margin would be about +6 points a hand — the crib and the dealer's pegging
    edge — and would look like a strategy that plays vastly better than itself.
    """
    same = heuristic_bot('self', 5)
    result = match.run_ladder(same, same, DEALS, np.random.default_rng(9))
    assert abs(result.margin) < 4 * result.stderr, (
        f'a bot scored {result.margin:+.4f} against itself; the seats are not being mirrored'
    )


def test_mirroring_gives_both_bots_the_dealer_seat_equally():
    """Both sides must earn crib points, and roughly the same amount of them."""
    same = heuristic_bot('self', 5)
    result = match.run_ladder(same, same, DEALS, np.random.default_rng(9))
    cribs = [result.by_source[side].get(driver.CRIB, 0.0) for side in (0, 1)]
    assert all(value > 0.5 for value in cribs), f'a side never scored a crib: {cribs}'
    assert abs(cribs[0] - cribs[1]) < 0.25, f'crib points are lopsided: {cribs}'


def test_the_dealer_seat_is_worth_about_six_points():
    """
    A sanity check on the decomposition, and on `seat_margin` meaning what its docstring says:
    it is dominated by the dealer's advantage, so the two seats come out near-equal and opposite.
    """
    same = heuristic_bot('self', 5)
    result = match.run_ladder(same, same, DEALS, np.random.default_rng(9))
    as_dealer, _ = result.seat_margin(DEALER)
    as_pone, _ = result.seat_margin(NON_DEALER)
    assert as_dealer > 3.0 and as_pone < -3.0
    assert abs(as_dealer + as_pone) < 1.0, 'the two seats should nearly cancel'


def test_a_better_bot_wins_by_a_measurable_margin():
    """Heuristic pegging against random pegging, with the discard held random for both."""
    better = heuristic_bot('heuristic', 5)
    worse = random_bot('random', 5)
    result = match.run_ladder(better, worse, DEALS, np.random.default_rng(11))
    assert result.margin > 4 * result.stderr
    # the gain has to show up in the part of the game that actually changed
    assert (result.by_source[0][driver.PEG] - result.by_source[1][driver.PEG]) > 0.3


def test_the_margin_is_antisymmetric():
    """Swapping the two bots must flip the sign and leave the size alone."""
    better, worse = heuristic_bot('heuristic', 5), random_bot('random', 5)
    forward = match.run_ladder(better, worse, DEALS, np.random.default_rng(11))
    reverse = match.run_ladder(worse, better, DEALS, np.random.default_rng(11))
    assert forward.margin == pytest.approx(-reverse.margin, abs=4 * forward.stderr)


def test_role_margin_compares_like_with_like():
    """
    `role_margin` is the per-seat number §11.2 asks for: the same seat, both bots. Unlike
    `seat_margin` it is not swamped by the dealer's advantage, so for identical bots it is ~0
    in both seats rather than +6 and -6.
    """
    same = heuristic_bot('self', 5)
    result = match.run_ladder(same, same, DEALS, np.random.default_rng(9))
    for seat in SEATS:
        assert abs(result.role_margin(seat)) < 0.5
    # and the overall margin is the mean of the two
    average = sum(result.role_margin(seat) for seat in SEATS) / 2
    assert average == pytest.approx(result.margin, abs=1e-9)


def test_points_by_source_add_up():
    same = heuristic_bot('self', 5)
    result = match.run_ladder(same, same, DEALS, np.random.default_rng(9))
    for side in (0, 1):
        by_source = sum(result.by_source[side].values())
        per_hand = result.points[side].mean()      # mean over the two seats
        assert by_source == pytest.approx(per_hand, rel=1e-6)


def test_game_ladder_alternates_the_first_deal():
    """
    Without alternating, the win rate carries cribbage's first-deal advantage rather than the
    difference between the bots (§11.2). Two identical bots must land near 50% overall.
    """
    same = heuristic_bot('self', 5)
    result = match.run_game_ladder(same, same, 600, np.random.default_rng(13))
    assert abs(result.win_rate - 0.5) < 4 * result.stderr
    assert result.games_dealing == result.games_receiving, 'the first deal must alternate evenly'


def test_every_matchup_sees_the_same_deals():
    """
    §11.3's second variance reduction: with a common seed, *every* pair in the ladder plays the
    same cards, so two matchups can be differenced against each other and not merely against
    their own noise.

    This holds only because `run_ladder` draws from the caller's generator and nothing else does
    — the random bots carry their own. Handing a bot the ladder's generator would desynchronize
    the deal stream the moment two matchups made a different number of random choices, and the
    damage would be invisible: every run still looks fine on its own.
    """
    seen = []
    for pair in ((heuristic_bot('a', 1), heuristic_bot('b', 2)),
                 (heuristic_bot('b', 2), heuristic_bot('a', 1)),
                 (random_bot('r', 11), heuristic_bot('a', 1))):
        rng = np.random.default_rng(7)
        deals = []
        real_deal = driver.deal

        def capture(generator, _real=real_deal, _into=deals):
            dealt = _real(generator)
            _into.append(dealt)
            return dealt

        driver.deal = capture
        try:
            match.run_ladder(pair[0], pair[1], 12, rng)
        finally:
            driver.deal = real_deal
        seen.append(deals)

    assert seen[0] == seen[1] == seen[2]
    assert len(seen[0]) == 12


def test_the_game_ladder_can_write_a_log():
    """
    §11.5's format needs a producer, and the ladder is it — the ~100k games §11.3 asks for are
    far too expensive to re-derive on demand.
    """
    game_log = log_module.GameLog(log_module.LogHeader(players=('contender', 'baseline')))
    result = match.run_game_ladder(heuristic_bot('c', 1), heuristic_bot('d', 2), 6,
                                   np.random.default_rng(4), game_log=game_log)

    assert len(game_log) > 0
    rows = game_log.to_array()
    assert len(rows) == len(game_log)
    # every game in the ladder is represented, and the ids are the ladder's own
    assert set(int(v) for v in rows['game_id']) == set(range(6))
    assert result.games_dealing + result.games_receiving == 6

    # the first deal alternates in the log too, not just in the tally
    firsts = {int(r['game_id']): int(r['dealer_seat']) for r in rows[rows['hand_no'] == 0]}
    assert firsts[0] != firsts[1]

    # and the records replay (§11.5's real claim: the log is sufficient, not just compact)
    replayed = driver.replay_hand(rows[0])
    assert tuple(replayed.points) == tuple(int(v) for v in rows[0]['points'])


def test_the_game_ladder_logs_nothing_when_not_asked():
    match.run_game_ladder(heuristic_bot('c', 1), heuristic_bot('d', 2), 4,
                          np.random.default_rng(4))


def test_the_first_deal_shows_up_in_the_split():
    """
    The split has to be able to see the advantage it exists to separate. Between identical bots
    the overall rate is ~50% while the two halves sit well above and below it — an earlier
    version tied the contender's seat to the first deal, so it dealt first in every game and the
    two halves were indistinguishable.
    """
    same = heuristic_bot('self', 5)
    result = match.run_game_ladder(same, same, 800, np.random.default_rng(13))
    dealing, _ = result.dealing
    receiving, _ = result.receiving
    assert dealing > receiving + 0.04, 'dealing first should be worth several points of win rate'
    assert abs((dealing + receiving) / 2 - result.win_rate) < 1e-9


# --------------------------------------------------------------------------------------
# mixed strategies on the ladder (DESIGN.md §6.9, §11.1.4)
# --------------------------------------------------------------------------------------

class Stub:
    """A policy with a fixed, deliberately mixed distribution over whatever is legal."""

    def __init__(self, weights):
        self.weights = weights          # rank -> relative weight
        self.asked = 0

    def _probabilities(self, legal):
        mass = np.array([self.weights.get(int(rank), 1.0) for rank in legal], dtype=float)
        return mass / mass.sum()

    def distribution(self, key, hand, legal):
        self.asked += 1
        return self._probabilities(legal)

    def best(self, key, hand, legal):
        return int(legal[int(np.argmax(self._probabilities(legal)))])

    def sample(self, key, hand, legal, rng):
        cumulative = np.cumsum(self._probabilities(legal))
        return int(legal[int(np.searchsorted(cumulative, rng.random()))])

    def __len__(self):
        return 1


def context_for(dealer_ranks, non_dealer_ranks):
    from version_3.src.core import cards, pegging
    from version_3.src.game.player import PlayContext

    hand = pegging.PeggingHand(dealer_ranks=list(dealer_ranks),
                               non_dealer_ranks=list(non_dealer_ranks))
    # real suited cards for those ranks: a policy reading flush information needs suits, and
    # the deck is the only place that encoding is defined
    deck = list(cards.get_deck())
    own = []
    for rank in non_dealer_ranks:
        card = next(c for c in deck if int(c) & 0xF == rank)
        deck.remove(card)
        own.append(int(card))
    own = tuple(own)
    return PlayContext(hand=hand, own_cards=own, scores=(0, 0), target=121)


def test_sampling_peg_follows_the_policys_distribution():
    """
    The ladder can only measure a mixed strategy if the bot actually plays one.

    `PolicyPeg` takes the argmax, which is a *pure* strategy and provably invariant to the
    softmax temperature — the reason a tuned rung and an untuned one tied at exactly +0.0000
    (§6.9). This checks the mixed bot reproduces its policy's distribution rather than collapsing
    it, which is the whole point of the class.
    """
    stub = Stub({0: 6.0, 4: 3.0, 7: 1.0})
    peg = bots.SamplingPeg(stub, np.random.default_rng(0))
    counts = defaultdict(int)
    for _ in range(6000):
        counts[peg.choose(context_for([1, 2, 3, 5], [0, 4, 7, 11]))] += 1

    total = sum(counts.values())
    expected = {0: 6 / 11, 4: 3 / 11, 7: 1 / 11, 11: 1 / 11}
    for rank, share in expected.items():
        assert counts[rank] / total == pytest.approx(share, abs=0.02), (rank, counts)


def test_a_mixed_bot_genuinely_varies_at_one_information_set():
    """
    A 'mixed' strategy that always returns the same card at the same information set is pure.

    Worth asserting separately: a plausible way to make sampling reproducible is to derive the
    draw from the position, which reads as random but is a deterministic function of the
    information set — and therefore exploitable by an opponent that knows the strategy.
    """
    peg = bots.SamplingPeg(Stub({0: 1.0, 4: 1.0, 7: 1.0, 11: 1.0}), np.random.default_rng(1))
    seen = {peg.choose(context_for([1, 2, 3, 5], [0, 4, 7, 11])) for _ in range(60)}
    assert len(seen) >= 3, f'the mixed bot played only {seen}'


def test_a_forced_play_costs_no_randomness():
    """One legal card is not a decision, so it must not consume a draw or ask the policy."""
    stub = Stub({})
    rng = np.random.default_rng(2)
    peg = bots.SamplingPeg(stub, rng)
    before = rng.bit_generator.state

    context = context_for([1, 2, 3, 5], [8, 8, 8, 8])
    assert len(context.legal_plays()) == 1
    assert peg.choose(context) == 8
    assert stub.asked == 0
    assert rng.bit_generator.state == before


def test_the_ladder_handles_a_stochastic_bot_and_still_comes_out_level():
    """
    Mirroring must still cancel when both sides randomize.

    A stochastic bot against a copy of itself has to average to zero the same way a
    deterministic one does; if it did not, every margin measured against a mixed rung would
    carry a bias that looks like skill.
    """
    left = bots.Bot('mixed a', bots.RandomDiscard(np.random.default_rng(3)),
                    bots.SamplingPeg(Stub({0: 2.0, 4: 1.0}), np.random.default_rng(4)))
    right = bots.Bot('mixed b', bots.RandomDiscard(np.random.default_rng(3)),
                     bots.SamplingPeg(Stub({0: 2.0, 4: 1.0}), np.random.default_rng(5)))
    result = match.run_ladder(left, right, 1500, np.random.default_rng(6))
    assert abs(result.margin) < 4 * result.stderr, (result.margin, result.stderr)


def test_argmax_rungs_ignore_temperature_and_sampled_rungs_do_not():
    """
    Pins the trap in §6.9 so it cannot come back silently.

    Two `PolicyPeg`s over the same values at different sharpness must agree on every card; two
    `SamplingPeg`s must not, or the ladder is once again scoring a different object than δ₂.
    """
    from version_3.src.stage2_pegging import policy as policy_module

    class Valued(Stub):
        def __init__(self, temperature):
            super().__init__({})
            self.temperature = temperature

        def _probabilities(self, legal):
            values = np.array([3.0, 2.0, 1.0, 0.0])[:len(legal)]
            weights = np.exp((values - values.max()) * self.temperature)
            return weights / weights.sum()

    soft, sharp = bots.PolicyPeg(Valued(0.5)), bots.PolicyPeg(Valued(20.0))
    for ranks in ([0, 4, 7, 11], [1, 3, 6, 9], [2, 5, 8, 12]):
        context = context_for([1, 2, 3, 5] if ranks[0] != 1 else [0, 4, 7, 11], ranks)
        assert soft.choose(context) == sharp.choose(context)

    picks = set()
    for temperature in (0.5, 20.0):
        peg = bots.SamplingPeg(Valued(temperature), np.random.default_rng(9))
        counts = defaultdict(int)
        for _ in range(2000):
            counts[peg.choose(context_for([1, 2, 3, 5], [0, 4, 7, 11]))] += 1
        picks.add(round(max(counts.values()) / sum(counts.values()), 1))
    assert len(picks) > 1, 'sampling must respond to temperature'


# --- §11.1.6: the outer-loop rungs -------------------------------------------------------


def _model_dir(tmp_path, monkeypatch, *, grid=None, complete=True):
    """A stand-in model directory, with `tables.model_dir` pointed at it."""
    from version_3.src.core import tables
    from version_3.src.stage1_discard import solver as stage1_solver
    from version_3.src.stage2_pegging import fast as fast_module
    from version_3.src.baselines import ladder

    directory = tmp_path / 'model'
    directory.mkdir()
    (directory / stage1_solver.SOLUTION_NAME).write_bytes(b'')
    if complete:
        (directory / fast_module.TABLE_NAME).write_bytes(b'')
    if grid is not None:
        np.save(directory / ladder.SERVE_GRID_NAME, np.asarray(grid, dtype=np.float64))

    monkeypatch.setattr(tables, 'model_dir', lambda name=None: directory)
    monkeypatch.setattr(stage1_solver, 'load_solution',
                        lambda path: {'discard_weights': np.zeros((2, 3, 15))})
    monkeypatch.setattr(fast_module, 'load_table', lambda path: object())
    return directory


def test_an_untrained_model_directory_yields_no_rung(tmp_path, monkeypatch):
    """
    The roster has to survive a model that has not been trained yet.

    Every other optional rung guards on the artefact existing, and a new one that raised on a
    fresh checkout instead would take the whole ladder down with it.
    """
    from version_3.src.baselines import ladder

    _model_dir(tmp_path, monkeypatch, complete=False)
    assert ladder.outer_loop_bot('absent', 'label', object(), object()) is None


def test_an_outer_loop_rung_serves_at_its_own_saved_grid(tmp_path, monkeypatch):
    """
    The grid travels with the table it was swept for.

    Two models trained at different temperatures live in different directories, and reading the
    sharpness from the wrong one is exactly the mix-up §11.1.5 had to correct — δ₂ measured
    through a grid the ladder never applied.
    """
    from version_3.src.baselines import ladder

    grid = [[10.0, 10.0, 15.0, 7.0], [15.0, 15.0, 20.0, 7.0]]
    _model_dir(tmp_path, monkeypatch, grid=grid)
    bot = ladder.outer_loop_bot('gridtuned', 'grid-tuned', object(), object())
    assert bot.name == 'grid-tuned'
    np.testing.assert_allclose(bot.pegger.policy.temperature, grid)


def test_a_model_without_a_grid_falls_back_to_the_scalar(tmp_path, monkeypatch):
    """A directory saved before the sweep existed must still build, at the swept scalar."""
    from version_3.src.baselines import ladder

    _model_dir(tmp_path, monkeypatch)
    bot = ladder.outer_loop_bot('tuned', 'tuned', object(), object())
    assert bot.pegger.policy.temperature == ladder.TUNED_TEMPERATURE


def test_the_outer_loop_rungs_bring_their_own_discard_policy(tmp_path, monkeypatch):
    """
    Both stages come from the same directory.

    These models re-solve stage 1 against their own pegging table each outer iteration, so a
    rung that reused the default discard weights would be measuring a pairing that was never
    trained together.
    """
    from version_3.src.baselines import ladder
    from version_3.src.stage1_discard import solver as stage1_solver

    _model_dir(tmp_path, monkeypatch)
    weights = np.zeros((2, 3, 15))
    weights[:, :, 4] = 1.0
    monkeypatch.setattr(stage1_solver, 'load_solution',
                        lambda path: {'discard_weights': weights})
    bot = ladder.outer_loop_bot('tuned', 'tuned', object(), object())
    assert (bot.discarder.best_slot == 4).all()
