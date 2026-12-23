"""
§5.8's loop for the EV model, and §5.9's warning about how to read it.

The two claims worth testing are not "it converges" -- §5.9 says a stopping rule is not a
convergence proof and version_4 confused the two -- but that the loop **closes** (each stage's
output is the next stage's input, in the right shape) and that the numbers reported are honest
about which of them is a proxy.

The interesting measured result lives here too: damping is load-bearing, and even damped the policy
does not stop moving, because what keeps moving is near-indifferent.
"""
from math import comb

import numpy as np
import pytest

from version_5.src.model import bulk as bulkmod
from version_5.src.model import crib as cribmod
from version_5.src.model import head as headmod
from version_5.src.model import loop
from version_5.src.model import shows as showmod
from version_5.src.model.bulk import Bulk
from version_5.src.model.discard import Pegging
from version_5.src.model.head import Head, holdings_of
from version_5.src.model.tabular import Tabular
from version_5.src.model.tail import Tail, boundary
from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.rules.size import MINI as SMALL
#: the board loop is tested at a smaller game than the discard loop above it. Its cost is
#: building the boundary -- a seat's keeps against its opponent's -- which falls with the
#: hand and not with the rounds or the iterations, and every claim below is about the
#: loop's bookkeeping rather than about cribbage (DESIGN.md §7.2)
from version_5.src.rules.size import TINY as BOARD


@pytest.fixture(scope='module')
def frozen():
    got = Tabular(SMALL)
    got.train(40_000, temperature=1.0, seed=1)
    return got


@pytest.fixture(scope='module')
def rounds(frozen):
    return loop.converge(SMALL, frozen, rounds=6, iterations=80)


def test_the_loop_closes(rounds):
    """Every round reports both numbers §5.9 asks for, and the clock is real."""
    assert len(rounds) == 6
    for at, one in enumerate(rounds):
        assert one.index == at
        assert one.epsilon >= 0.0
        assert one.seconds > 0.0
        assert set(one.moved) == (set() if at == 0 else set(SEAT_SLOTS))


def test_the_priors_settle(rounds):
    """
    The beliefs stop moving -- the **proxy**, and the looser of the two numbers §5.9 wants.

    Asserted on the trend rather than a threshold: what matters is that the loop is contracting, and
    a threshold here would be fitting a constant to one mini-size run.
    """
    shifts = [one.keeps_shift for one in rounds[1:]]
    assert shifts[-1] < shifts[0] / 4, f'the keep prior is not settling: {shifts}'
    assert all(s >= 0 for s in shifts)


def test_damping_is_what_makes_it_settle(frozen):
    """
    §5.9's claim, measured: both stages best-responding at once **does not converge**. Undamped, the
    policy keeps turning over a third of its hand classes every round; damped it falls to single
    figures. This is the comparison version_4 never ran.
    """
    damped = loop.converge(SMALL, frozen, rounds=5, iterations=80)
    flat = loop.converge(SMALL, frozen, rounds=5, iterations=80, schedule=lambda t: 1.0)
    assert np.mean([r.churn for r in flat[1:]]) > np.mean([r.churn for r in damped[1:]])
    assert np.mean([r.churn for r in flat[1:]]) > 0.2, 'undamped should stay far from settled'


def test_what_keeps_moving_is_near_indifferent(frozen):
    """
    **Why the churn plateaus instead of reaching zero.** The classes that flip are ones where two
    splits are worth nearly the same, so a small creep in the belief tips them -- measured at a
    median top-two margin of 0.003 to 0.08 against 0.66 to 1.26 for the classes that hold still.

    That is benign for the model's value and fatal for a stopping rule stated on movement, which is
    exactly why §5.9 says to state it on `epsilon` instead.
    """
    crib, table = cribmod.crib_for(SMALL), showmod.table_for(SMALL)
    leaf = boundary(Tail(frozen), SMALL)
    hands = bulkmod.representatives(SMALL)
    weights = bulkmod.cardinalities(SMALL, hands)

    keeps = thrown = None
    gaps = []
    for index in range(5):
        head = Head(SMALL, leaf, keeps=keeps)
        head.solve(80)
        fast = Bulk(SMALL, crib, Pegging.of(head), table)
        values = fast.values(hands, Seat.DEALER)
        fresh = {seat: bulkmod.sweep(fast, seat, hands) for seat in SEAT_SLOTS}
        if thrown is not None:
            flipped = (fresh[Seat.DEALER] != thrown[Seat.DEALER]).any(axis=1)
            if flipped.any():
                got = np.sort(values, axis=1)
                margin = got[:, -1] - got[:, -2]
                gaps.append((float(np.median(margin[flipped])),
                             float(np.median(margin[~flipped]))))
        thrown = fresh
        want = headmod.keeps_of(SMALL, thrown, hands, weights)
        keeps = want if keeps is None else keeps + (want - keeps) / (index + 2)

    assert gaps, 'nothing flipped, so there is nothing to attribute'
    for moved, held in gaps:
        assert moved < held, f'flipping classes should be the close ones: {moved:.4f} vs {held:.4f}'


def test_the_keep_joint_the_loop_builds_is_one_the_head_takes(frozen):
    """
    §5.8's feedback has to be the shape the next round's head reads, floor and all.

    **The floor is on the keeps, not on the pairs.** Every keep must carry mass -- a zero there is
    one the head would solve an unconstrained strategy at, which is what the floor exists to stop.
    A *pair* may still be zero, and one that no deal produces has to be: `head.surviving` drives
    four aces against four aces to zero, and flooring that back would put the head to work on a
    position the game cannot deal.
    """
    n = len(holdings_of(SMALL, 0))
    fast = Bulk(SMALL, cribmod.crib_for(SMALL),
                Pegging(np.zeros((n, n)), np.ones((n, n)), SMALL), showmod.table_for(SMALL))
    hands = bulkmod.representatives(SMALL)
    weights = bulkmod.cardinalities(SMALL, hands)
    thrown = {seat: bulkmod.sweep(fast, seat, hands) for seat in SEAT_SLOTS}

    got = headmod.keeps_of(SMALL, thrown, hands, weights)
    assert got.shape == (n, n)
    assert got.sum() == pytest.approx(1.0)
    assert (got.sum(axis=0) > 0).all() and (got.sum(axis=1) > 0).all()
    assert np.array_equal(got == 0.0, headmod.surviving(SMALL) == 0.0)
    Head(SMALL, lambda node, mine, theirs: 0.0, keeps=got).step()


def test_class_sizes_weight_the_feedback():
    """
    **A class sweep needs the weights and a sample does not.** Classes span 4 to 24 holdings, so
    tallying a swept policy unweighted would build a prior over classes where the game deals over
    holdings -- and nothing downstream would look wrong.
    """
    hands = bulkmod.representatives(SMALL)
    got = bulkmod.cardinalities(SMALL, hands)
    assert got.sum() == comb(SMALL.deck, SMALL.dealt)
    assert got.min() < got.max(), 'if these were equal the weighting would be pointless'


def test_round_zero_solves_against_the_deal_and_not_a_uniform_prior(frozen):
    """
    A uniform keep prior models nothing -- a keep of four distinct ranks has 256 ways to be dealt
    and four of a kind has one. Round zero used to solve against uniform by omission, and it is a
    real best response that every later round is averaged against (§5.9), not a throwaway.
    """
    got = headmod.dealt(SMALL)
    assert got.sum() == pytest.approx(1.0)
    assert np.array_equal(got == 0.0, headmod.surviving(SMALL) == 0.0)
    assert (got.sum(axis=0) > 0).all()

    n = got.shape[0]
    uniform = np.full((n, n), 1.0 / (n * n))
    assert 0.5 * np.abs(got - uniform).sum() > 0.1, 'if these agreed there would be nothing to fix'


def test_the_starting_belief_is_a_parameter(frozen):
    """It has to be, or a caller with a better prior -- a previous run's -- cannot hand it over."""
    mine = headmod.dealt(SMALL).copy()
    out = loop.converge(SMALL, frozen, rounds=1, iterations=20, keeps=mine)
    assert len(out) == 1
    assert out[0].value == pytest.approx(
        loop.converge(SMALL, frozen, rounds=1, iterations=20)[0].value, abs=1e-9)


def test_the_schedule_is_a_running_mean_over_the_rounds():
    """
    §5.9's damping, as the property rather than the formula.

    **The formula had an off-by-one that only shows up as a weighting.** `_blend` takes round zero
    whole and then steps, so the step at round `t` must be `1 / (t + 1)` for the belief to be the
    mean of the responses so far. version_4's `1 / (t + 2)` starts at a third instead of a half and
    leaves round zero with `2 / (T + 1)` of the final belief -- double every other round, forever,
    and round zero is the one that best-responds to `dealt` before any policy exists.

    Asserted at three horizons, because the excess decays with `T`: a check at one length could pass
    on a rule that is wrong at the length actually run.
    """
    for rounds in (2, 3, 6, 10):
        weight = np.zeros(rounds)
        for index in range(rounds):
            if index == 0:
                weight[0] = 1.0                    # `_blend` has nothing to average into yet
                continue
            step = loop.running(index)
            weight[:index] *= (1.0 - step)
            weight[index] = step
        assert weight.sum() == pytest.approx(1.0), f'{rounds} rounds do not form a distribution'
        assert weight.max() == pytest.approx(weight.min()), (
            f'over {rounds} rounds the weights are {weight}, not a mean')
        assert weight[0] == pytest.approx(1.0 / rounds)


#: what the round checkpoint is keyed against, beside the lattice -- any tuple will do here
ROUND_SPEC = (2_000, 1.0, 1)


@pytest.fixture(scope='module')
def tiny_board():
    """A board loop small enough to run several times in a test: a few classes, a few iterations."""
    frozen = Tabular(BOARD)
    frozen.train(ROUND_SPEC[0], temperature=ROUND_SPEC[1], seed=ROUND_SPEC[2])
    return frozen, bulkmod.representatives(BOARD)[:40]


def test_a_resumed_board_is_the_run_that_was_not_interrupted(tiny_board, tmp_path):
    """
    §6.7's contract at the round: stopping and resuming must give the run that never stopped.

    **Compared round for round, not just at the end.** A resume that restored the belief but not
    the throws would still produce a plausible trajectory -- the next round would simply measure its
    churn against nothing -- so the `moved` figures are checked too, and they are the quantity that
    would go quietly wrong.
    """
    from version_5.src.model.board import Lattice

    frozen, hands = tiny_board
    lattice = Lattice.affine(BOARD)
    whole = loop.at_board(BOARD, frozen, (60, 60), lattice, rounds=3, iterations=8,
                          tolerance=0.0, spec=ROUND_SPEC, hands=hands)

    root = tmp_path / 'rounds'
    first = loop.at_board(BOARD, frozen, (60, 60), lattice, rounds=2, iterations=8,
                          tolerance=0.0, spec=ROUND_SPEC, hands=hands, root=root)
    assert len(first) == 2
    rest = loop.at_board(BOARD, frozen, (60, 60), lattice, rounds=3, iterations=8,
                         tolerance=0.0, spec=ROUND_SPEC, hands=hands, root=root)

    assert len(rest) == len(whole) == 3
    for got, want in zip(rest, whole):
        assert got.index == want.index
        assert got.value == pytest.approx(want.value, abs=1e-12), f'round {got.index} value'
        assert got.pone == pytest.approx(want.pone, abs=1e-12)
        assert got.keeps_shift == pytest.approx(want.keeps_shift, abs=1e-12)
        assert set(got.moved) == set(want.moved), f'round {got.index} lost its churn'
        for seat, share in want.moved.items():
            assert got.moved[seat] == pytest.approx(share, abs=1e-12)


def test_a_board_keyed_to_another_lattice_does_not_resume(tiny_board, tmp_path):
    """
    The leaf reads `W` out of the lattice, so a surface that moved makes a different loop.

    §6.7's recorded failure is the silent one: resuming across a changed lattice would read as a
    finished board and be a mixture of two surfaces.
    """
    from version_5.src.model.board import Lattice

    frozen, hands = tiny_board
    root = tmp_path / 'rounds'
    loop.at_board(BOARD, frozen, (60, 60), Lattice.affine(BOARD), rounds=2, iterations=8,
                  tolerance=0.0, spec=ROUND_SPEC, hands=hands, root=root)
    moved = Lattice.affine(BOARD, slope=0.004)
    got = loop.at_board(BOARD, frozen, (60, 60), moved, rounds=2, iterations=8,
                        tolerance=0.0, spec=ROUND_SPEC, hands=hands, root=root)
    assert [one.index for one in got] == [0, 1], 'it resumed across a different lattice'


def test_the_settled_rule_reads_the_undamped_movement(tiny_board, tmp_path):
    """
    §5.9's distinction, as a test: a damped proxy shrinks whether or not anything settled.

    A schedule of `1/(t+1)` divides the reported shift by the round number, so a bar stated against
    the reported figure is met eventually by arithmetic alone. Checked by running the same loop with
    a `settled` bar that the *damped* figure clears early and the *raw* one does not: if the rule
    read the damped number it would stop on the first round it was offered.
    """
    from version_5.src.model.board import Lattice

    frozen, hands = tiny_board
    lattice = Lattice.affine(BOARD)
    loose = loop.at_board(BOARD, frozen, (60, 60), lattice, rounds=6, iterations=8,
                          tolerance=0.0, hands=hands, spec=ROUND_SPEC)

    # the damped shift after the first few rounds, and what it was before the schedule divided it
    damped = [one.keeps_shift for one in loose]
    raw = [one.keeps_shift / loop.running(one.index) for one in loose]
    assert raw[1] > damped[1], 'the schedule is not damping, so this test proves nothing'

    # a bar between the two: the damped figure is under it, the raw one is over
    bar = (damped[1] + raw[1]) / 2.0
    assert damped[1] < bar < raw[1]
    stopped = loop.at_board(BOARD, frozen, (60, 60), lattice, rounds=6, iterations=8,
                            tolerance=0.0, hands=hands, spec=ROUND_SPEC, settled=bar)
    assert len(stopped) > 2, (
        'it stopped on the damped figure, which shrinks on the schedule rather than on convergence')


def test_a_board_is_filed_under_its_own_position(tmp_path):
    """Two positions get two directories, and the transpose is not the same board (§4.3)."""
    assert loop.board_root((120, 120), root=tmp_path) == tmp_path / 'boards' / 'p_120_d_120'
    assert loop.board_root((0, 0), root=tmp_path) != loop.board_root((0, 1), root=tmp_path)
    assert loop.board_root((7, 3), root=tmp_path) != loop.board_root((3, 7), root=tmp_path)


def test_a_board_root_is_a_usable_checkpoint_directory(tiny_board, tmp_path):
    """
    The path a board is filed under round-trips through `Checkpoint`.

    Worth its own test because the two halves are written apart: `board_root` builds a name and
    `checkpoint.SAFE_KEY` governs what may live in it, and a separator or a stray character in the
    directory would only surface as a refusal thousands of boards into a sweep.
    """
    from version_5.src.model.board import Lattice

    frozen, hands = tiny_board
    lattice = Lattice.affine(BOARD)
    root = loop.board_root((60, 60), root=tmp_path)
    first = loop.at_board(BOARD, frozen, (60, 60), lattice, rounds=2, iterations=8,
                          tolerance=0.0, hands=hands, spec=ROUND_SPEC, root=root)
    assert sorted(one.name for one in root.glob('*.npz')) == ['round0000.npz', 'round0001.npz']

    # the resume reads them back out of that directory rather than re-solving
    again = loop.at_board(BOARD, frozen, (60, 60), lattice, rounds=2, iterations=8,
                          tolerance=0.0, hands=hands, spec=ROUND_SPEC, root=root)
    assert [one.value for one in again] == [one.value for one in first]
    # the restored rounds carry the *original* timings, which is what `scalars` rides along for
    assert [one.seconds for one in again] == [one.seconds for one in first]


def test_the_play_is_solved_as_hard_as_the_belief_deserves():
    """
    §4.4's budget, spent against §5.9's movement rather than flat.

    While the discard is still turning over, the belief the head solved against is wrong by more
    than the head's own gap, so a tighter solve buys nothing that survives the round. CFR's gap
    falls about as `1 / sqrt(T)`, so the schedule quadruples to halve it -- and only once the
    movement has fallen below where that trade pays.
    """
    assert loop.tighten(1.0) == 400, 'round zero moves the whole belief; do not overpay'
    assert loop.tighten(0.2) == 400
    assert loop.tighten(0.09) == 800
    assert loop.tighten(0.02) == 1600
    assert loop.tighten(0.001) == 3200
    assert loop.tighten(0.0) == 3200, 'a settled belief takes the cap, not an unbounded budget'

    # monotone, so a quieter round is never solved less hard than a noisier one
    shifts = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.0]
    got = [loop.tighten(s) for s in shifts]
    assert got == sorted(got), f'not monotone in the movement: {got}'
    assert max(got) == 3200, 'the cap is the cap'
    assert loop.tighten(0.001, base=100, cap=400) == 400, 'the cap binds before the factor does'


def test_a_converged_run_can_be_tightened_without_being_re_solved(tiny_board):
    """
    **A deliberate relaxation of §6.7, and the guard that makes it safe.**

    Strictly, solving later rounds harder makes a different loop and its stored rounds should
    refuse. The exemption is that `tighten` returns the base until the belief has nearly stopped
    moving, so the early rounds are solved identically -- and re-running them would spend hours
    reproducing numbers already on disk. So the digest keys on the **base**, and a run may be
    tightened in place.

    What the digest no longer separates, the checkpoint records: `BoardRound.budget` carries what
    each round actually spent, so a reader can always tell a tightened run from a flat one even
    though a resume cannot refuse one.
    """
    from version_5.src.model.board import Lattice

    frozen, hands = tiny_board
    lattice = Lattice.affine(BOARD)
    args = (BOARD, (60, 60), ROUND_SPEC)
    flat = loop.board_digest(*args, 400, lattice, hands, loop.running, 0)
    assert flat == loop.board_digest(*args, (400, 800), lattice, hands, loop.running, 0)
    assert flat == loop.board_digest(*args, (400, 3200), lattice, hands, loop.running, 0)

    # a different *base* is still a different loop, because it changes round zero
    assert flat != loop.board_digest(*args, 800, lattice, hands, loop.running, 0)
    assert flat != loop.board_digest(*args, (800, 3200), lattice, hands, loop.running, 0)


def test_a_round_records_the_iterations_it_spent(tiny_board, tmp_path):
    """The budget is not in the digest, so it has to be in the artifact (see the test above)."""
    from version_5.src.model.board import Lattice

    frozen, hands = tiny_board
    got = loop.at_board(BOARD, frozen, (60, 60), Lattice.affine(BOARD), rounds=2,
                        iterations=(8, 32), tolerance=0.0, hands=hands, spec=ROUND_SPEC,
                        root=tmp_path / 'rounds')
    assert [one.budget for one in got] == [8, 8], (
        'the belief is still moving, so both rounds take the base')

    restored = loop._rounds_from(
        np.load(tmp_path / 'rounds' / 'round0001.npz', allow_pickle=True))
    assert [one.budget for one in restored] == [one.budget for one in got]
