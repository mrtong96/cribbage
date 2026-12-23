"""
The solved band on disk (§18.6 W9).

Storage is where a long sweep's work is either kept or quietly lost, so the checks are on the two
ways that happens: a round trip that does not return what went in, and a board served against a tree
it was not solved on — which does not fail, it answers every lookup with another position's move.

The quantisation is checked as a *bound* rather than as equality, because it is not lossless: a cell
is held to 1/255. That is deliberate and measured — it makes a board 1.73 MB against 4.85, and 0.002
on a probability is four orders below the band the oracle judges the model to.
"""
from itertools import combinations

import numpy as np
import pytest

from version_4.src.discard.nodes import THROWS, nodes as discard_nodes
from version_4.src.discard.serving import canonical_view
from version_4.src.pegging import win_shelf
from version_4.src.rules.cards import hand
from version_4.src.rules.seats import Seat

#: half a step, which is the rounding, plus the float32 the quotient is returned in. Without the
#: second term the bound is exceeded by 3e-11 and reads as a storage bug rather than as arithmetic.
TOLERANCE = 0.5 / win_shelf.SCALE + float(np.finfo(np.float32).eps)


class Fake:
    """A node with what the signature, the reader and `head_serving.Solved` all read."""

    def __init__(self, mark):
        self.series = (mark,)
        self.count = mark
        self.turn = 0
        self.last = -1
        self.said_go = 0
        self.laid = ((), ())
        self.fresh = 0
        self.acts = [0, 1, 2]
        self.leaf = None

    def key(self):
        return (self.series, self.count, self.turn, self.last, self.said_go,
                self.laid, self.fresh)


def tree(size=4, shift=0):
    return [Fake(index + shift) for index in range(size)]


def mark(nodes=None):
    """The tree digest a board is stored under, which is the only thing `read` checks."""
    return win_shelf.stamp(nodes if nodes is not None else tree())


def strategy():
    return {0: np.array([[0.25, 0.75], [1.0, 0.0]]),
            2: np.array([[0.5, 0.25, 0.25]])}


# --------------------------------------------------------------------------- the round trip

def test_a_board_comes_back_as_it_went_in(tmp_path):
    nodes = tree()
    curve = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    win_shelf.save(str(tmp_path), (110, 108), strategy(), curve, mark(nodes))

    got, back = win_shelf.read(str(tmp_path), (110, 108), mark(nodes))
    assert set(got) == {0, 2}
    for index, want in strategy().items():
        assert got[index].shape == want.shape
        assert np.abs(got[index] - want).max() <= TOLERANCE
    assert (back == curve).all()


def test_the_quantisation_is_bounded_not_lossless(tmp_path):
    """
    Held to 1/255, which is what makes a board 1.73 MB instead of 4.85. The bound is the claim; a
    test asserting equality would be asserting something the format does not offer.
    """
    nodes = tree()
    rng = np.random.default_rng(0)
    raw = rng.random((7, 3))
    raw /= raw.sum(axis=1, keepdims=True)
    win_shelf.save(str(tmp_path), (100, 100), {0: raw}, np.zeros((1, 1, 2)), mark(nodes))
    got, _curve = win_shelf.read(str(tmp_path), (100, 100), mark(nodes))
    assert np.abs(got[0] - raw).max() <= TOLERANCE
    assert np.abs(got[0] - raw).max() > 0.0, 'if this were exact the format would be bigger'


def test_a_strategy_that_is_not_a_distribution_is_refused(tmp_path):
    """Outside `[0, 1]` the packing would wrap, so it raises rather than storing nonsense."""
    with pytest.raises(ValueError, match='not a distribution'):
        win_shelf.save(str(tmp_path), (100, 100), {0: np.array([[1.5, -0.5]])},
                       np.zeros((1, 1, 2)), mark())


def test_a_board_solved_on_another_tree_is_refused(tmp_path):
    """
    A strategy is keyed on node *index*. Against a renumbered tree it does not fail to answer -- it
    answers with a different position's move, at every node, silently.
    """
    win_shelf.save(str(tmp_path), (110, 110), strategy(), np.zeros((1, 1, 2)), mark())
    with pytest.raises(ValueError, match='different tree'):
        win_shelf.read(str(tmp_path), (110, 110), mark(tree(shift=9)))


def test_the_file_name_says_which_board_it_is(tmp_path):
    """Pone then dealer, the order a game is scored in, and zero-padded so a listing sorts."""
    assert win_shelf.name((99, 108)) == 'board_099_108.npz'
    assert win_shelf.name((108, 99)) == 'board_108_099.npz'


# --------------------------------------------------------------------------- the shelf

def test_the_shelf_finds_what_the_sweep_left(tmp_path):
    nodes = tree()
    for score in ((120, 120), (119, 120), (120, 119)):
        win_shelf.save(str(tmp_path), score, strategy(), np.zeros((1, 1, 2)), mark(nodes))

    shelf = win_shelf.Shelf(str(tmp_path), nodes)
    assert len(shelf) == 3
    assert (120, 119) in shelf
    assert (118, 118) not in shelf
    assert shelf.at((120, 120)) is not None


def test_a_board_the_sweep_never_reached_is_none_not_an_error(tmp_path):
    """
    The band is a band: most of the lattice is outside it, and a rung has to fall back there rather
    than fail. `coverage` is what says how much of a ladder run was actually the solved model.
    """
    win_shelf.save(str(tmp_path), (120, 120), strategy(), np.zeros((1, 1, 2)), mark())
    shelf = win_shelf.Shelf(str(tmp_path), tree())

    assert shelf.at((120, 120)) is not None
    assert shelf.at((60, 60)) is None
    assert shelf.coverage == pytest.approx(0.5)


def test_the_shelf_holds_only_a_few_boards_unpacked(tmp_path):
    """
    A board is 1.73 MB packed and 68 MB unpacked, so the band cannot be resident -- and does not
    need to be, because a hand is played at one board and asks it for a handful of decisions.
    """
    nodes = tree()
    scores = [(100 + i, 100) for i in range(6)]
    for score in scores:
        win_shelf.save(str(tmp_path), score, strategy(), np.zeros((1, 1, 2)), mark(nodes))

    shelf = win_shelf.Shelf(str(tmp_path), nodes, cached=2)
    for score in scores:
        shelf.at(score)
    assert len(shelf.held) == 2
    assert list(shelf.held) == scores[-2:], 'the oldest should have been dropped, not the newest'


def test_asking_twice_unpacks_once(tmp_path):
    nodes = tree()
    win_shelf.save(str(tmp_path), (110, 110), strategy(), np.zeros((1, 1, 2)), mark(nodes))
    shelf = win_shelf.Shelf(str(tmp_path), nodes)
    first = shelf.at((110, 110))
    assert shelf.at((110, 110)) is first, 'a second ask rebuilt the board'
    assert shelf.coverage == 1.0


# --------------------------------------------------------------------------- the rung

class Recorder:
    """Stands in for `OpeningPegging`, remembering which solved head it was pointed at."""

    def __init__(self):
        self.solved = None
        self.saw = []

    def values(self, seat, state, legal, memory):
        self.saw.append(self.solved)
        return np.zeros(1)


def rung(tmp_path, boards=((120, 120),)):
    nodes = tree()
    for score in boards:
        win_shelf.save(str(tmp_path), score, strategy(), np.zeros((1, 1, 2)), mark(nodes))
    default = object()
    band = win_shelf.BandPegging(win_shelf.Shelf(str(tmp_path), nodes), default, None,
                                 np.zeros((1, 2, 1)))
    band.inner = Recorder()
    return band, default


def test_the_board_is_read_from_the_hero_side_and_flipped_for_the_dealer(tmp_path):
    """
    `memory['board']` is `(mine, theirs)` from whoever is asking, and a file is `(pone, dealer)`.
    Getting this backwards does not fail -- it serves the mirror board, which at (119, 120) is the
    one where the hero is *behind* rather than ahead.
    """
    band, _default = rung(tmp_path)
    assert band.board_of(Seat.PONE, {'board': (119, 120)}) == (119, 120)
    assert band.board_of(Seat.DEALER, {'board': (119, 120)}) == (120, 119)


def test_a_bot_that_was_never_told_the_board_falls_back_rather_than_guessing(tmp_path):
    band, default = rung(tmp_path)
    assert band.board_of(Seat.PONE, {}) is None
    assert band.board_of(Seat.PONE, None) is None


def test_inside_the_band_it_pegs_off_that_board_and_outside_it_off_the_frozen_head(tmp_path):
    """
    This is the whole point of the rung, and it is also what makes the ladder result readable: off
    the band it has to be *exactly* the rung it is being compared against, or the comparison
    measures the fallback as well as the band.
    """
    band, default = rung(tmp_path)
    band.values(Seat.PONE, None, None, {'board': (120, 120)})
    band.values(Seat.PONE, None, None, {'board': (60, 60)})

    on, off = band.inner.saw
    assert on is not default, 'a solved board did not displace the frozen head'
    assert off is default, 'an unsolved board served something other than the frozen head'
    assert (band.on_band, band.off_band) == (1, 1)
    assert band.coverage == pytest.approx(0.5)


def test_a_board_is_recombined_once_and_then_remembered(tmp_path):
    """
    `candidates` folds the crib over the basis for all 15 throws at every keep. That is per *board*,
    not per decision -- a hand asks for one discard, and a game asks the same board for dozens.
    """
    band, _default = rung(tmp_path)
    first = band.candidates_at((120, 120))
    assert first is not None
    before = band.shelf.asked
    assert band.candidates_at((120, 120)) is first
    assert band.shelf.asked == before, 'the shelf was asked twice for one board'


def test_an_unsolved_board_caches_its_absence_too(tmp_path):
    """Otherwise every discard outside the band re-lists the directory looking for a miss."""
    band, _default = rung(tmp_path)
    assert band.candidates_at((60, 60)) is None
    before = band.shelf.asked
    assert band.candidates_at((60, 60)) is None
    assert band.shelf.asked == before


# ------------------------------------------------------------------- the discard off a stored board

#: a value per `(keep class, throw class)` that is distinct for each pair, so a test can tell which
#: cell an answer came from. Filled rather than solved: what is under test is the *mapping*.
def priced_table():
    rows = discard_nodes()
    keeps = int(rows.keep_index.max()) + 1
    classes = int(rows.throw_class.max()) + 1
    grid = np.arange(keeps * classes, dtype=np.float64).reshape(keeps, classes)
    grid = (grid % 97) / 97.0
    return np.stack([grid, grid], axis=-1)


def rating(tmp_path, six, seat, options, board=(120, 120)):
    band, _default = rung(tmp_path)
    table = priced_table()
    band.candidates_at = lambda score: table if score == (120, 120) else None
    rate = win_shelf.throws(band, lambda *a, **k: np.full(len(options), -99.0))
    return rate(seat, six, options, {'board': board}), table


def test_a_throw_is_priced_by_the_pair_it_names_not_by_where_it_sits(tmp_path):
    """
    §3.7's quiet failure, in the one place W9 re-implements it: a canonical form un-applied wrongly
    returns a legal discard -- the right pair *of the wrong hand* -- and nothing downstream notices.
    So the answer has to follow the physical cards through a reordering of the option list.
    """
    six = hand('5H 5S 5C JD 2H 9S')
    options = [tuple(pair) for pair in combinations(six, 2)]
    got, _table = rating(tmp_path, six, Seat.PONE, options)

    shuffled = list(reversed(options))
    again, _table = rating(tmp_path, six, Seat.PONE, shuffled)
    assert dict(zip(map(frozenset, options), got)) == dict(
        zip(map(frozenset, shuffled), again))


@pytest.mark.parametrize('six', [hand('5H 5S 5C JD 2H 9S'), hand('AH 2H 3H 4H 5H 6H'),
                                 hand('AS 3D 7C 9H KD TS')])
def test_every_throw_reads_the_cell_its_own_classes_name(six):
    """
    The value of a throw is `priced[keep class, throw class]` for *that* throw, which is what makes
    serving a lookup instead of a solve. Checked against the classes read straight off the node
    table, so a transposed index or an off-by-one in `THROWS` shows up as a wrong cell.
    """
    rows = discard_nodes()
    table = priced_table()
    node, ordered = canonical_view(six)

    class Band:
        def board_of(self, seat, memory):
            return (120, 120)

        def candidates_at(self, score):
            return table

    options = [tuple(pair) for pair in combinations(six, 2)]
    rate = win_shelf.throws(Band(), None)
    got = rate(Seat.PONE, six, options, {'board': (120, 120)})

    want = {}
    for index, (first, second) in enumerate(THROWS):
        keep = int(rows.keep_index[node, index])
        klass = int(rows.throw_class[node, index])
        want[frozenset((ordered[first], ordered[second]))] = table[keep, klass, 0]
    for option, value in zip(options, got):
        assert value == pytest.approx(want[frozenset(option)])


def test_the_dealer_is_served_the_complement(tmp_path):
    """
    The stored table is `W` **to the pone** at both slots, so the dealer's own win probability is
    `1 - W`. Serving it unflipped does not fail -- it plays the discard that loses the game.
    """
    six = hand('5H 5S 5C JD 2H 9S')
    options = [tuple(pair) for pair in combinations(six, 2)]
    pone, _table = rating(tmp_path, six, Seat.PONE, options)
    dealer, _table = rating(tmp_path, six, Seat.DEALER, options)

    assert np.allclose(pone + dealer, 1.0)
    assert pone.argmax() != dealer.argmax(), 'the two seats want the same throw here'


def test_off_the_band_the_discard_falls_through(tmp_path):
    """
    Which is what makes the ladder result readable: outside the shelf the rung has to be the one it
    is measured against, not a degraded version of itself.
    """
    six = hand('5H 5S 5C JD 2H 9S')
    options = [tuple(pair) for pair in combinations(six, 2)]
    got, _table = rating(tmp_path, six, Seat.PONE, options, board=(60, 60))
    assert (got == -99.0).all()


# ------------------------------------------------------------------- the crossed decomposition

def test_the_frozen_rung_never_reaches_the_shelf(tmp_path):
    """
    `parts='discard'` has to differ from the champion in the discard *alone*, so its pegging must
    be the score-free head even at a board the sweep solved. Otherwise the two halves of the
    decomposition both carry the opening and cannot add up to the whole.
    """
    band, default = rung(tmp_path)
    band.frozen = True
    band.values(Seat.PONE, None, None, {'board': (120, 120)})

    assert band.inner.saw == [default]
    assert (band.on_band, band.off_band) == (0, 1)


def test_an_unknown_part_is_refused():
    """A typo would otherwise fall through to `both` and be reported as a decomposition."""
    with pytest.raises(ValueError, match='parts must be one of'):
        win_shelf.policy('nowhere', None, None, None, parts='pegging')


# ------------------------------------------------------------------- resuming from a shelf

def test_a_board_carries_the_value_the_boards_below_it_read(tmp_path):
    """
    A shelf holding policies but no values cannot be resumed from. `W` is what a successor reads
    as a constant, and it exists nowhere else once the solving process is gone.
    """
    win_shelf.save(str(tmp_path), (120, 119), strategy(), np.zeros((1, 1, 2)), mark(),
                   value=0.4208, keep_dist=np.full((3, 2), 0.5), rounds=8, settled='moved 0.0009')

    row = win_shelf.summary(str(tmp_path), (120, 119))
    assert row['value'] == pytest.approx(0.4208)
    assert row['rounds'] == 8 and row['settled'] == 'moved 0.0009'
    assert row['keep_dist'].shape == (3, 2)


def test_a_shelf_becomes_a_resume(tmp_path):
    """
    Which is the whole point: a band already solved is not solved again when the threshold moves.
    `Progress.record` writes both lattice entries, so the mirrored state comes back too.
    """
    from version_4.src.lattice.state import SCORES

    win_shelf.save(str(tmp_path), (120, 119), strategy(), np.zeros((1, 1, 2)), mark(),
                   value=0.4208, rounds=8)
    win_shelf.save(str(tmp_path), (119, 120), strategy(), np.zeros((1, 1, 2)), mark(),
                   value=0.3195, rounds=8)

    got = win_shelf.progress(str(tmp_path), np.zeros((SCORES, SCORES, 2)))
    assert got.done == {(120, 119), (119, 120)}
    assert got.win[120, 119, 0] == pytest.approx(0.4208)
    assert got.win[119, 120, 1] == pytest.approx(1.0 - 0.4208), 'the mirrored entry was not set'


def test_a_valueless_board_is_refused_rather_than_skipped(tmp_path):
    """
    The failure this exists to prevent: the board is passed over, and every board below it reads
    its successor out of the stale artifact. Nothing downstream would catch that.
    """
    from version_4.src.lattice.state import SCORES

    win_shelf.save(str(tmp_path), (120, 119), strategy(), np.zeros((1, 1, 2)), mark())
    with pytest.raises(ValueError, match='without its value'):
        win_shelf.progress(str(tmp_path), np.zeros((SCORES, SCORES, 2)))
