"""
The paired observation, and the control that is M13's acceptance (DESIGN.md §4.6, §9.2, §9.6).

**The control is the first test here because it is the only one that validates the instrument.**
A ladder checked against bots whose relative strength is already known is checked against a
judgement; a rung against itself scoring one half is a number the harness owes whatever the bots
turn out to be worth. version_4's first board-aware attempt was unmeasurable and version_3's
identical bots finished 126-65, both from the same seat-for-role confusion, and this is the check
that catches it.

**It is exact rather than statistical, and more exact than version_5 managed.** The two arms of a
pair are one game with the labels exchanged, so a rung against itself splits *every* pair rather
than averaging to a half over many. version_5 seeded each bot's stream by person and measured
0.4993 +/- 0.0056 for its EV model; seeding by chair removes that noise, so the control is 0.5 to
the last digit for a mixed rung as much as a deterministic one -- and a driver asymmetry shows on
the first pair rather than after ten thousand.

What the rest checks is that the pairing is the pairing: one deck across both arms, the deal
swapped and nothing else, nil-nil a board like any other, and an observation reproducible from its
own fields.
"""
import pytest

from version_6.src.bot.serving import Bot
from version_6.src.bot.simple import Greedy, Uniform
from version_6.src.ladder import pairs, rate
from version_6.src.ladder.pairs import Observation
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import NARROW, STANDARD
from version_6.src.store import artifact

#: a lopsided board, a near-target one and nothing at all: the control owes a half at each
BOARDS = [None, (100, 60), (STANDARD.target - 1, STANDARD.target - 2)]


def rungs(kind, **rest):
    """Two instances of one rung, which is all a control is."""
    return kind('self', seed=1, **rest), kind('self', seed=2, **rest)


class Watcher(Bot):
    """
    Any bot, with the seats it was asked to discard in kept.

    It delegates rather than reimplements, so what it watches is the real bot answering. The
    discard is the question worth recording: it is asked once per seat per hand, so the first
    entry says which chair this bot took in the opening hand.
    """

    __slots__ = ('inner', 'seats')

    def __init__(self, inner):
        super().__init__(inner.name)
        self.inner, self.seats = inner, []

    def throws(self, state) -> dict:
        self.seats.append(state.seat)
        return self.inner.throws(state)

    def lays(self, state) -> dict:
        return self.inner.lays(state)

    def reseed(self, value: int) -> None:
        super().reseed(value)
        self.inner.reseed(value)


@pytest.mark.parametrize('board', BOARDS)
def test_a_rung_against_itself_splits_every_pair(board):
    """
    §4.6's acceptance. **Exactly** one half, and by construction rather than on average.

    Each pair is one game played twice with the two people exchanged, so whoever wins it wins as
    `first` in one arm and as `second` in the other. Any pair that is not a split is a game whose
    outcome depended on which argument slot a bot was passed in, which is the driver, the seating
    join or the seeding and nothing about cribbage.
    """
    got = pairs.observe(*rungs(Greedy), STANDARD, 8, seed=3, board=board)
    assert set(got.scores) == {0.5}, 'every pair is a split'
    assert got.score == 0.5 and got.decisive == 0


@pytest.mark.parametrize('kind,rest', [(Uniform, {}), (Greedy, {'temperature': 1.0})])
def test_the_control_is_exact_for_a_rung_that_draws_as_well(kind, rest):
    """
    The stronger half, which is what seeding by chair buys.

    `Uniform` draws on every decision it makes and a warm `Greedy` draws on most, so under
    version_5's per-person seeding both arms would diverge and the control would only be a half on
    average. Seeding by the chair makes the two arms the same game, so these are exact too -- and
    a control that is exact needs no sample size to be believed.
    """
    got = pairs.observe(*rungs(kind, **rest), STANDARD, 8, seed=11, board=(90, 40))
    assert set(got.scores) == {0.5}


def test_both_arms_of_a_pair_are_dealt_the_same_cards():
    """
    One deck per pair, which is where the variance reduction comes from (§9.2).

    The games diverge in length once the scores do; what has to hold is that the k-th hand of
    each comes off the same deck, and the first hand is where that is visible without replaying
    anything.
    """
    forward, back = pairs.play_pair(Greedy('g'), Uniform('u'), STANDARD, seed=19)
    assert forward.hands[0].pone == back.hands[0].pone
    assert forward.hands[0].dealer == back.hands[0].dealer
    assert forward.hands[0].starter == back.hands[0].starter


def test_the_deal_is_what_swaps_and_the_board_is_not():
    """
    §4.6's mirror as it is actually performed: the board is seat-oriented and stays put while the
    two people exchange chairs. A board flipped alongside the people would move each person's
    score with them and measure the same seating twice.
    """
    watched = Watcher(Greedy('g'))
    forward, back = pairs.play_pair(watched, Uniform('u'), STANDARD, seed=23, board=(70, 30))
    assert watched.seats[0] is Seat.DEALER, 'the first bot deals the first arm'
    assert Seat.PONE in watched.seats, 'and sits as the pone in the other'
    assert forward.hands[0].board == back.hands[0].board == (70, 30)


def test_nil_nil_is_a_board_and_not_a_second_mode():
    """One module and one driver, because a measurement from nothing is the degenerate case."""
    spelled = pairs.observe(Greedy('g'), Uniform('u'), STANDARD, 4, seed=2, board=(0, 0))
    assert pairs.observe(Greedy('g'), Uniform('u'), STANDARD, 4, seed=2) == spelled
    assert spelled.board == (0, 0)


def test_an_observation_is_reproducible_from_its_own_fields():
    """Two observations with different seeds share no deck, and one seed is one observation."""
    def once(seed):
        return pairs.observe(Greedy('g'), Uniform('u'), NARROW, 4, seed=seed)

    assert once(7) == once(7)
    assert once(7) != once(8)


def test_a_pair_scores_two_nil_a_split_or_nothing():
    """A split is one game won each and not a third kind of result, so the score is a number."""
    got = pairs.observe(Greedy('g'), Uniform('u'), STANDARD, 12, seed=31)
    assert set(got.scores) <= {0.0, 0.5, 1.0}
    assert got.pairs == 12


def test_the_summary_counts_decisive_pairs_rather_than_pairs():
    """
    §9.6's sizing rule, which is a property of the observation and not of the run that made it.

    A split cancels from the numerator and the denominator both, so a budget set by pairs played
    is set by the wrong number -- version_4 measured 82% splits for a one-ply bot against itself.
    """
    got = Observation('a', 'b', (0, 0), (1.0, 0.5, 0.0, 0.5, 1.0), 0)
    assert got.pairs == 5 and got.decisive == 3
    assert got.split_rate == pytest.approx(0.4)
    assert got.score == pytest.approx(0.6)
    assert got.error > 0.0


def test_a_matchup_with_no_spread_does_not_claim_to_be_certain():
    """
    The floor on `error`, which is what keeps a fit from dividing by zero on its own control.

    A matchup whose pairs all scored alike has an empirical variance of exactly zero, and the
    easiest way to produce one is to split every pair -- which is precisely what a rung against
    itself does. Weighted by `1 / error ** 2`, a zero there is an infinite weight and the whole
    field is fitted to that one row. Below two pairs there is no spread to measure at all, so the
    answer is the widest error rather than the narrowest.
    """
    flat = Observation('a', 'b', (0, 0), (0.5,) * 8, 0)
    assert flat.error == pytest.approx(0.5 / 8) and flat.decisive == 0
    assert Observation('a', 'b', (0, 0), (1.0,), 0).error == 0.5, 'one pair is not a spread'
    assert Observation('a', 'b', (0, 0), (), 0).error == 0.5


def test_the_heuristic_sits_far_enough_above_random_to_be_separated():
    """
    §9.7's one requirement of the field, measured through the instrument that will rate it.

    Over 200 pairs the heuristic scores 0.9925 +/- 0.0043 and never loses one, which is what makes
    a ladder that cannot separate these two a broken ladder rather than an unlucky one. A smaller
    run is used here; the bound is set well inside the measured figure so it is a floor and not a
    restatement of one sample.
    """
    got = pairs.observe(Greedy('g'), Uniform('u'), STANDARD, 40, seed=5)
    assert got.score > 0.9, f'{got}'
    assert got.decisive > 35, 'and almost nothing is a split, so the evidence is real'


def test_a_run_survives_being_stored_and_read_back(tmp_path):
    """
    Everything an observation carries, through a file: both names, the board, the seed, and the
    per-pair scores at their original lengths. The scores are the part a ragged packing can lose,
    so two matchups of different lengths are stored together on purpose.
    """
    run = (Observation('greedy', 'uniform', (0, 0), (1.0, 0.5, 1.0), 0),
           Observation('warm', 'uniform', (100, 60), (0.5,) * 5, 3))
    path = pairs.save(run, tmp_path / 'deep' / 'run.npz', STANDARD)
    assert path.exists(), 'the parent directory is created'
    assert pairs.load(path, STANDARD) == run
    assert pairs.load(path) == run, 'and a reader that is only looking need not say the size'
    assert pairs.load(pairs.save((), tmp_path / 'none.npz', STANDARD), STANDARD) == ()


def test_a_run_from_another_game_refuses_to_be_pooled(tmp_path):
    """
    **The failure a filename cannot prevent.** A score of 0.62 looks the same whatever deck
    produced it, so observations from two sizes would pool into one rating table with nothing
    reading wrong. The artifact is keyed to the `Size`, so the wrong one is refused rather than
    averaged in.
    """
    path = pairs.save([Observation('a', 'b', (0, 0), (1.0,), 0)], tmp_path / 'run.npz', STANDARD)
    with pytest.raises(artifact.StaleArtifact, match='keyed to'):
        pairs.load(path, NARROW)


def test_a_run_written_to_an_older_shape_is_refused(tmp_path, monkeypatch):
    """`PACKING` rides in the generator, so a shape change is caught by a check already there."""
    monkeypatch.setattr(pairs, '_GENERATOR', 'ladder.pairs/0')
    path = pairs.save([Observation('a', 'b', (0, 0), (1.0,), 0)], tmp_path / 'run.npz', STANDARD)
    monkeypatch.undo()
    with pytest.raises(artifact.StaleArtifact, match='made by'):
        pairs.load(path, STANDARD)


def test_continuing_from_the_next_seed_plays_decks_this_run_has_not(tmp_path):
    """
    §9.2's accumulation, which is why a stored run carries its seed.

    Six pairs from one seed and six taken as three plus three must be the same six, because
    `observe` walks `seed, seed + 1, ...` and `next_seed` is where it stopped. If they match, a
    continued run is dealing decks the first run did not -- and version_5's separate table of
    next seeds has nothing left to disagree with.
    """
    whole = pairs.observe(Greedy(), Uniform(), NARROW, 6, seed=40)
    head = pairs.observe(Greedy(), Uniform(), NARROW, 3, seed=40)
    assert head.next_seed == 43
    tail = pairs.observe(Greedy(), Uniform(), NARROW, 3, seed=head.next_seed)
    assert head.scores + tail.scores == whole.scores


def test_a_stored_field_rates(tmp_path):
    """
    **M13's acceptance, end to end**: play the field, store it, read it back, fit it.

    Merging is concatenation because an observation is immutable and names both of its rungs, so
    two runs stored separately pool by being added -- which is the whole of what version_5's
    `Ledger.merge` did.
    """
    first = [pairs.observe(Greedy(), Uniform(), STANDARD, 12, seed=60)]
    second = [pairs.observe(Greedy('warm', temperature=1.0), Uniform(), STANDARD, 12, seed=80)]
    one = pairs.save(first, tmp_path / 'one.npz', STANDARD)
    two = pairs.save(second, tmp_path / 'two.npz', STANDARD)

    got = rate.fit(pairs.load(one, STANDARD) + pairs.load(two, STANDARD))
    assert got.rating(rate.ANCHOR) == 0.0
    assert got.rating('greedy') > 0.0 and got.rating('warm') > 0.0
    assert got.los('greedy', rate.ANCHOR) > 0.9


@pytest.mark.parametrize('board', BOARDS)
def test_a_rung_against_itself_takes_nothing_from_either_seat(board):
    """
    **`seated`'s own control, and as exact as `observe`'s.** The counterfactual game seats the
    base in both chairs on the same deck, and with chairs seeded by where they sit the arm where
    the hero deals is that game with the dealer relabelled -- so a hero that *is* the base differs
    from it nowhere, and every deck reads `0.5` for both seats.
    """
    hero = Uniform('self', seed=9)
    pone, dealer = pairs.seated(hero, rungs(Uniform), STANDARD, 8, seed=3, board=board)
    assert set(pone.scores) == {0.5} and set(dealer.scores) == {0.5}


def test_the_two_seats_add_up_to_the_pair_deck_by_deck():
    """
    **Nothing a pair measured is lost by reading it by seat.** The pair's share is
    `pone + dealer - 0.5` on every deck and not merely on average, because the counterfactual's
    win enters the two seats with opposite signs and cancels.
    """
    pone, dealer = pairs.seated(Greedy('g'), rungs(Uniform), NARROW, 12, seed=50)
    whole = pairs.observe(Greedy('g'), Uniform('self', seed=1), NARROW, 12, seed=50)
    assert [p + d - 0.5 for p, d in zip(pone.scores, dealer.scores)] == list(whole.scores)
    assert pone.board == dealer.board == whole.board
    assert (pone.first, dealer.first, pone.second) == ('g@pone', 'g@dealer', 'self')


def test_a_seat_is_read_against_the_board_and_not_against_half_its_games():
    """
    At a board the dealer nearly always wins, a raw win rate says how the board leans. The
    seat's reading is differenced against the base in the same chair, so a stronger hero shows a
    gain from the dealer's chair even where both of them win from it almost every time.
    """
    pone, dealer = pairs.seated(Greedy('g'), rungs(Uniform), NARROW, 40, seed=7)
    assert all(one in (0.0, 0.5, 1.0) for one in pone.scores + dealer.scores)
    assert pone.score > 0.5 and dealer.score > 0.5


def test_the_counterfactual_refuses_one_object_in_both_chairs():
    """One bot reseeded for both chairs plays the second chair's stream from the first."""
    one = Uniform('self', seed=1)
    with pytest.raises(ValueError, match='two instances'):
        pairs.seated(Greedy('g'), (one, one), NARROW, 1)
