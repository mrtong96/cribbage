"""
§5.2's fallback `W`, and whether the recurrence it solves is the one §5.6 states.

Two things can go wrong here and they fail differently. The **ladder** is a compression of §5.3's
award order into one array, and a wrong one produces a lattice that is smooth, plausible and
mis-scored near the target -- so it is checked against `leaf.crossed_first`, which is what the
solver itself reads. The **recurrence** is exact given its inputs, so it is checked against games
actually played by the players the histogram came from: the DP claims to predict their win rate,
and that claim is falsifiable.
"""
import numpy as np
import pytest

from version_5.src.jit import dealing, leaf
from version_5.src.model import bootstrap
from version_5.src.model.board import Lattice
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.play import Award
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import MINI as S


class Uniform:
    """A player with no opinion, so a sample of hands costs nothing to produce."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)
        return self

    def discard(self, state):
        held = tuple(int(c) for c in state.held)
        pick = self.rng.choice(len(held), state.size.thrown, replace=False)
        return tuple(held[int(i)] for i in pick)

    def choose(self, state):
        legal = list(state.legal)
        return int(legal[int(self.rng.integers(len(legal)))])


@pytest.fixture(scope='module')
def sampled():
    return bootstrap.observe(S, Uniform(1), Uniform(2), draws=4_000, seed=7)


# --- the ladder --------------------------------------------------------------------------------

def test_the_ladder_answers_the_race_the_way_the_solver_does():
    """
    **§7.1's rule.** `leaf.crossed_first` is what the head reads to decide a crossing, so the
    ladder this module builds has to agree with it at *every* pair of needs -- not at a sampled few,
    since the disagreement would be at the rare boards near the target where the two seats race.
    """
    room = leaf.reach(S)
    dealing.seed(3)
    deck, into = dealing.fresh(S), np.zeros((2, S.dealt), dtype=np.int64)
    players = {Seat.PONE: Uniform(4), Seat.DEALER: Uniform(5)}
    checked = 0

    for _ in range(60):
        got = rules_hand.play(rules_hand.deal(S, deck, into), {Seat.PONE: 0, Seat.DEALER: 0}, S,
                              lambda state: players[state.seat].discard(state),
                              lambda state: players[state.seat].choose(state))
        gp, gd = got.scores[Seat.PONE], got.scores[Seat.DEALER]
        ladder = bootstrap.ladder_of(got.awards, room)
        for x in range(1, room + 1):
            for y in range(1, room + 1):
                want = leaf.crossed_first(gp, gd, ladder, x, y)
                mine = (leaf.PONE if x <= gp and (y > gd or ladder[x] < y)
                        else leaf.DEALER if y <= gd else leaf.NOBODY)
                assert mine == want, f'needs ({x}, {y}) on gains ({gp}, {gd})'
                checked += 1
    assert checked > 10_000


def test_the_ladder_records_the_dealers_total_at_each_rung():
    """An award jumps several rungs at once, and every rung it passes was reached at that moment."""
    awards = (Award(Seat.DEALER, 2, 'heels'), Award(Seat.PONE, 5, 'run'),
              Award(Seat.DEALER, 3, 'fifteen'), Award(Seat.PONE, 1, 'last'))
    got = bootstrap.ladder_of(awards, 40)
    assert got[0] == 0, 'entry 0 is before anything scored'
    assert list(got[1:6]) == [2] * 5, 'the pone passed rungs 1 to 5 with the dealer on 2'
    assert got[6] == 5, 'and rung 6 with the dealer on 5'
    assert got[7] > 10_000, 'a rung the pone never reached must not look reachable'


# --- the histograms ----------------------------------------------------------------------------

def test_a_hand_answers_the_race_for_a_rectangle_of_boards(sampled):
    """
    The ladder is monotone, so one hand settles every `(x, y)` it could settle -- which is what
    makes a few thousand hands enough to fill a table the whole lattice reads.
    """
    tail = sampled.tails()
    assert tail[0, 0] == sampled.hands
    assert (sampled.first <= tail).all(), 'the pone cannot cross first more often than both cross'
    assert sampled.first[1:, 1:].sum() > 0


def test_no_hand_leaves_the_board_where_it_found_it(sampled):
    """§5.3's play awards the last card to somebody, which is what makes the lattice a DAG."""
    assert sampled.joint[0, 0] == 0


def test_a_board_that_cannot_be_left_is_refused():
    """A joint with mass on `(0, 0)` would make a board depend on itself, silently and as a zero."""
    got = bootstrap.Outcomes(S, np.ones((3, 3), dtype=np.int64),
                             np.zeros((4, 4), dtype=np.int64), 9)
    with pytest.raises(ValueError, match='not a DAG'):
        bootstrap.solve(got)


# --- the recurrence ----------------------------------------------------------------------------

def test_the_lattice_is_antisymmetric_and_bounded(sampled):
    """§4.3 over every live board, and a probability that left `[0, 1]` would mean a lost case."""
    got = bootstrap.solve(sampled)
    live = got.values[:S.target, :S.target, :]
    assert live.min() >= 0.0 and live.max() <= 1.0
    assert got.antisymmetry() < 1e-12


def test_a_solved_board_is_taken_and_not_recomputed(sampled):
    """§8's answer is to a better question, so it replaces this one rather than being blended."""
    board = (S.target - 2, S.target - 3)
    plain = bootstrap.solve(sampled)
    forced = bootstrap.solve(sampled, known={board: 0.125})
    assert forced.at(board[0], board[1], Seat.PONE) == pytest.approx(0.125)
    assert plain.at(board[0], board[1], Seat.PONE) != pytest.approx(0.125)


def test_an_override_moves_the_board_a_hand_below_it_the_other_way(sampled):
    """
    **§4.3's flip, isolated.** A board is only worth overriding if what is under it moves, and the
    direction it moves is the test: the successor is read as `1 - w`, because the pone of the next
    hand is the dealer of this one. So making the band *better* for the seat dealt to there makes
    the board one hand below *worse* for the seat dealt to here.

    Asserted one hand below, where the parity is known. Further down it is not -- a board reached
    over an unknown number of hands is reached by either seat -- so a deeper version of this test
    would have no predicted sign at all, which is how the flip hides.
    """
    board = (S.target - 2, S.target - 3)
    gains = np.unravel_index(int(sampled.joint.argmax()), sampled.joint.shape)
    below = (board[1] - int(gains[0]), board[0] - int(gains[1]))
    assert min(below) >= 0, 'the modal hand has to fit under this board for the test to mean it'

    low = bootstrap.solve(sampled, known={board: 0.0})
    high = bootstrap.solve(sampled, known={board: 1.0})
    assert high.at(below[0], below[1], Seat.PONE) < low.at(below[0], below[1], Seat.PONE)


def test_an_override_reaches_all_the_way_down(sampled):
    """
    Refilling the band has to change the answer at nil-nil or the bootstrap is not bootstrapping.

    The *sign* is deliberately not asserted: `(0, 0)` reaches a given board over a number of hands
    that is not fixed, so the seat holding the deal there is not fixed either and neither is the
    direction. Only that it moved.
    """
    board = (S.target - 2, S.target - 3)
    low = bootstrap.solve(sampled, known={board: 0.0})
    high = bootstrap.solve(sampled, known={board: 1.0})
    assert abs(high.at(0, 0, Seat.PONE) - low.at(0, 0, Seat.PONE)) > 1e-6


def test_the_dealer_is_ahead_at_nil_nil(sampled):
    """
    §9.6's fact about cribbage, arrived at from the histogram rather than asserted into it.

    The deal is worth something, so the pone of the first hand is behind -- and a lattice that said
    otherwise would have the seat flip in the successor term backwards, which is §4.3's bug and is
    invisible in any check that does not know which way the game leans.
    """
    got = bootstrap.solve(sampled)
    assert got.at(0, 0, Seat.PONE) < 0.5
    assert got.at(0, 0, Seat.DEALER) > 0.5


def test_the_dp_predicts_the_win_rate_of_the_players_it_watched(sampled):
    """
    **The acceptance test.** The recurrence is exact given its histogram, so the claim it makes is
    about the players: whatever the pone's chances are from a board, the DP should have said so.

    Checked by playing whole games with the same policies from a board near the end, where a game
    is short enough to run many of and where the race term -- the part with any subtlety in it --
    carries most of the answer.
    """
    got = bootstrap.solve(sampled)
    board = (S.target - 4, S.target - 4)
    want = got.at(board[0], board[1], Seat.PONE)

    dealing.seed(101)
    deck, into = dealing.fresh(S), np.zeros((2, S.dealt), dtype=np.int64)
    players = {Seat.PONE: Uniform(6), Seat.DEALER: Uniform(7)}
    games, won = 3_000, 0
    for _ in range(games):
        scores, hero = dict(zip((Seat.PONE, Seat.DEALER), board)), Seat.PONE
        while True:
            played = rules_hand.play(rules_hand.deal(S, deck, into), scores, S,
                                     lambda state: players[state.seat].discard(state),
                                     lambda state: players[state.seat].choose(state))
            if played.winner is not None:
                won += int((played.winner is Seat.PONE) == (hero is Seat.PONE))
                break
            # the deal alternates (§5.6), so the hero changes role and the scores swap with it
            scores = {Seat.PONE: played.scores[Seat.DEALER], Seat.DEALER: played.scores[Seat.PONE]}
            hero = hero.other

    rate = won / games
    error = (rate * (1.0 - rate) / games) ** 0.5
    assert abs(rate - want) < 4.0 * error, (f'the DP says {want:.4f} and {games:,} games played '
                                            f'{rate:.4f} +/- {error:.4f}')


def test_the_four_cases_partition_probability(sampled):
    """
    A board's hand does exactly one of four things, and the terms are assembled from two tables
    that were built separately -- so a term counted twice, or a boundary off by one between the
    tails and the race, shows up here as mass that is not one and nowhere else. The value would
    still be a plausible number in `[0, 1]`.
    """
    tail = sampled.tails() / sampled.hands
    first = sampled.first / sampled.hands
    joint = sampled.joint / sampled.hands
    reach = sampled.reach

    for pone in range(0, S.target, 11):
        for dealer in range(0, S.target, 11):
            x, y = S.target - pone, S.target - dealer
            xi, yi = min(x, reach + 1), min(y, reach + 1)
            mass = (first[xi, yi]                        # both crossed, the pone first
                    + (tail[xi, yi] - first[xi, yi])     # both crossed, the dealer first
                    + (tail[xi, 0] - tail[xi, yi])       # the pone alone
                    + (tail[0, yi] - tail[xi, yi])       # the dealer alone
                    + joint[:xi, :yi].sum())             # nobody, and the board moves
            assert mass == pytest.approx(1.0, abs=1e-12), f'at ({pone}, {dealer})'


def test_the_answer_is_not_affine(sampled):
    """
    **What the whole exercise buys.** §5.2's fixture is `0.5 + 0.002 * (h - v)`, so on the diagonal
    it is flat at one half and every board with the same lead is worth the same. A real `W` is
    neither: the deal alternates, so how many hands are left decides who holds it when the game
    ends, and the diagonal rises and falls with that parity.

    Asserted as a shape rather than a value -- the fixture is beaten if the diagonal moves at all,
    and the parity shows as the diagonal turning back on itself at least once.
    """
    got = bootstrap.solve(sampled)
    walk = np.array([got.at(n, n, Seat.PONE) for n in range(S.target)])
    assert np.ptp(walk) > 0.1, 'a diagonal this flat would be the affine fixture again'

    turns = np.diff(np.sign(np.diff(walk)))
    assert np.count_nonzero(turns) >= 2, 'the parity effect turns the diagonal more than once'


def test_two_samples_of_the_same_players_agree(sampled):
    """
    The recurrence is exact given its histogram, so what is left is sampling error in the histogram
    -- and if that dominated, the lattice would be an expensive random number.
    """
    other = bootstrap.observe(S, Uniform(11), Uniform(12), draws=4_000, seed=99)
    a = bootstrap.solve(sampled).values[:S.target, :S.target, 0]
    b = bootstrap.solve(other).values[:S.target, :S.target, 0]
    assert np.abs(a - b).mean() < 0.02


# --- the artifact ------------------------------------------------------------------------------

def test_a_lattice_built_for_another_game_is_absent_rather_than_wrong(tmp_path, sampled):
    """
    One tree holds one of these, so a caller at another size must get `None` and fall back -- not
    a lattice indexed for a different target, and not an exception either, since meeting one is
    ordinary rather than faulty.
    """
    from version_5.src.rules.size import STANDARD

    bootstrap.save(bootstrap.solve(sampled), sampled, root=tmp_path)
    assert bootstrap.load(S, root=tmp_path) is not None
    if bootstrap.keyed_to(STANDARD) != bootstrap.keyed_to(S):
        assert bootstrap.load(STANDARD, root=tmp_path) is None


def test_nothing_stored_is_not_an_error(tmp_path):
    """The question is 'is there a better lattice available', and 'no' is an answer."""
    assert bootstrap.load(S, root=tmp_path) is None


def test_what_is_stored_reads_back_as_what_was_solved(tmp_path, sampled):
    """A lattice that changed in the round trip would move every number the trainer reports."""
    want = bootstrap.solve(sampled)
    bootstrap.save(want, sampled, root=tmp_path)
    got = bootstrap.load(S, root=tmp_path)
    assert np.array_equal(got.values, want.values)
    assert got.size == want.size


# --- the boundary conditions -------------------------------------------------------------------

def test_a_board_solved_for_another_objective_is_not_a_boundary(tmp_path):
    """
    **§5.2's EV model shares the boards directory and does not share its units.** It was solved
    against `Lattice.affine`, so its stored value is an affine image of a point differential that
    lands in `[0, 1]` and reads exactly like a win probability. Pinning the lattice to one would
    propagate it to every board underneath.

    Nothing in the round file says which objective produced it -- `__meta__` carries a digest and
    no objective -- so the exclusion is by name, and this is what holds the name in place.
    """
    from version_5.src.model import surface

    assert (0, 0) in surface.OTHER_OBJECTIVE
    root = tmp_path / 'boards' / 'p_0_d_0'
    root.mkdir(parents=True)
    rows = np.zeros((2, 9), dtype=np.float64)
    rows[:, 6] = 0.4970
    np.savez(root / 'round001.npz', scalars=rows)

    assert (0, 0) not in surface.restored(S, root=tmp_path).records
    assert (0, 0) in surface.restored(S, root=tmp_path, skip=()).records
