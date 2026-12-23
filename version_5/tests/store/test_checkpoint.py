"""
Resuming a killed run (DESIGN.md §6.7, §8).

M6's second acceptance: **a killed run resumes without re-solving.** version_4 lost two sweeps to
kills with no traceback (§6.8), and at 14,641 boards a restart is the whole budget.

The kill is simulated the only way that proves anything: solve some units, throw the object away,
build a fresh one over the same directory, and check that the second run does strictly the work the
first did not. Counting the units actually solved is what makes it a test rather than an assertion
that some files exist.
"""
import pathlib

import numpy as np
import pytest

from version_5.src.rules.size import MINI, STANDARD
from version_5.src.store import artifact
from version_5.src.store.checkpoint import Checkpoint

DIGEST = artifact.digest_of(STANDARD)
UNITS = tuple(f'board_{n:03d}' for n in range(12))


def _staging(root):
    """
    Any in-flight staging file left behind.

    Looks at every entry rather than globbing: staging names begin with a dot so that a directory
    scan cannot mistake one for a unit, and a glob would skip them for the same reason -- which
    would make this assertion pass without checking anything.
    """
    return [path.name for path in pathlib.Path(root).iterdir() if '.writing' in path.name]


def fresh(root, keyed_to=DIGEST, requires=()):
    return Checkpoint(root, keyed_to=keyed_to, generator='sweep', requires=requires)


def solve(key):
    """Stand-in for solving a board: deterministic, so a re-solve is comparable."""
    n = int(key.rsplit('_', 1)[1])
    return {'values': np.arange(n, n + 4, dtype=np.int64),
            'policy': np.full(3, n, dtype=np.float32)}


def run(board, units=UNITS, stop_after=None):
    """The loop, which is the same whether the run is fresh or resumed. Returns what it solved."""
    solved = []
    for key in units:
        if board.done(key):
            continue
        board.record(key, solve(key))
        solved.append(key)
        if stop_after is not None and len(solved) >= stop_after:
            break
    return solved


# --- M6's second acceptance -----------------------------------------------------------------------

def test_a_killed_run_resumes_without_redoing_what_it_finished(tmp_path):
    first = run(fresh(tmp_path), stop_after=5)
    assert first == list(UNITS[:5])

    # the kill: the object is gone, only the directory survives
    second = run(fresh(tmp_path))
    assert second == list(UNITS[5:]), 'the resumed run redid work or skipped work'
    assert fresh(tmp_path).completed() == UNITS


def test_a_resumed_run_that_finishes_solves_nothing(tmp_path):
    run(fresh(tmp_path))
    assert run(fresh(tmp_path)) == [], 'a completed run should have nothing left to do'


def test_what_was_stored_is_what_comes_back(tmp_path):
    board = fresh(tmp_path)
    run(board, stop_after=3)
    for key in UNITS[:3]:
        got = fresh(tmp_path).restore(key)
        expected = solve(key)
        assert np.array_equal(got['values'], expected['values'])
        assert np.array_equal(got['policy'], expected['policy'])


def test_progress_reports_against_a_total(tmp_path):
    board = fresh(tmp_path)
    run(board, stop_after=3)
    assert '3/12' in board.progress(12)


# --- the digest, checked per unit -----------------------------------------------------------------

def test_units_from_before_a_rules_change_are_not_treated_as_done(tmp_path):
    """
    §6.7's renumbered tree, per unit. A resumed run must refuse what predates the change rather than
    blending it with new results -- and blending is what would happen silently.
    """
    run(fresh(tmp_path), stop_after=4)
    after = fresh(tmp_path, keyed_to=artifact.digest_of(MINI))
    assert after.completed() == (), 'stale units must not read as done'
    assert after.done('board_000') is False
    assert run(after) == list(UNITS), 'everything is redone against the new digest'


def test_a_stale_unit_is_replaced_rather_than_left_beside_the_new_one(tmp_path):
    run(fresh(tmp_path), stop_after=2)
    after = fresh(tmp_path, keyed_to=artifact.digest_of(MINI))
    run(after, units=UNITS[:2])
    assert after.completed() == UNITS[:2]
    assert fresh(tmp_path).completed() == (), 'the old digest no longer finds them'


def test_sweeping_unusable_units_says_what_it_removed(tmp_path):
    """
    §6.7's complaint about version_4 is that the significant events were the silent ones, so a
    resumed run that deletes its predecessor's work reports it.
    """
    run(fresh(tmp_path), stop_after=3)
    after = fresh(tmp_path, keyed_to=artifact.digest_of(MINI))
    assert after.sweep_unusable() == UNITS[:3]
    assert list(tmp_path.glob('*.npz')) == []


# --- version_4's shelf-without-values, per unit ---------------------------------------------------

def test_a_unit_missing_what_a_resume_needs_is_refused_at_the_record(tmp_path):
    """
    Caught when it is written rather than when it is read. version_4's shelf was discovered to be
    unusable long after the run that wrote it had finished.
    """
    board = fresh(tmp_path, requires=('values', 'policy'))
    with pytest.raises(artifact.IncompleteArtifact, match='reads as done and is not'):
        board.record('board_000', {'policy': np.ones(3)})


def test_a_unit_written_without_the_requirement_does_not_read_as_done(tmp_path):
    lax = fresh(tmp_path)
    lax.record('board_000', {'policy': np.ones(3)})
    assert lax.done('board_000')

    strict = fresh(tmp_path, requires=('values', 'policy'))
    assert not strict.done('board_000'), 'a unit that cannot be resumed from is not done'
    assert run(strict, units=('board_000',)) == ['board_000']


# --- a kill during a unit -------------------------------------------------------------------------

def test_a_unit_killed_mid_write_does_not_read_as_done(tmp_path):
    """
    The narrow window the atomic rename exists for. One file per unit means a kill costs at most the
    unit in flight -- but only if a partial file is never visible under the real name.
    """
    board = fresh(tmp_path)
    run(board, stop_after=2)

    class Unwritable:
        def __array__(self, *args, **kwargs):
            raise RuntimeError('killed mid-write')

    with pytest.raises(Exception):
        board.record('board_002', {'values': Unwritable()})

    assert not board.done('board_002')
    assert board.completed() == UNITS[:2], 'the finished units are untouched'
    assert not _staging(tmp_path)
    assert run(fresh(tmp_path)) == list(UNITS[2:]), 'the resumed run picks up the killed unit'


def test_a_corrupt_unit_is_redone_rather_than_trusted(tmp_path):
    board = fresh(tmp_path)
    run(board, stop_after=4)
    (tmp_path / 'board_001.npz').write_bytes(b'truncated')

    assert not board.done('board_001')
    assert run(fresh(tmp_path)) == ['board_001'] + list(UNITS[4:])


# --- keys -----------------------------------------------------------------------------------------

def test_a_key_that_is_not_a_safe_filename_is_refused(tmp_path):
    board = fresh(tmp_path)
    for bad in ('../escape', 'with space', 'slash/in/it', ''):
        with pytest.raises(ValueError, match='not a usable unit key'):
            board.done(bad)


def test_discarding_a_unit_makes_it_be_redone(tmp_path):
    board = fresh(tmp_path)
    run(board, stop_after=3)
    assert board.discard('board_001')
    assert not board.discard('board_001'), 'discarding twice reports nothing to do the second time'
    assert run(fresh(tmp_path)) == ['board_001'] + list(UNITS[3:])


def test_each_unit_carries_its_own_provenance(tmp_path):
    """A resumed run is a mixture of sessions, and §6.7's determinism note is about telling which."""
    board = fresh(tmp_path)
    board.record('board_000', solve('board_000'), seed=11, samples=500)
    got = board.restore('board_000').provenance
    assert got['generator'] == 'sweep'
    assert got['seed'] == 11 and got['samples'] == 500


def test_another_workers_in_flight_write_is_not_mistaken_for_a_unit(tmp_path):
    """
    A regression, and the reason unit keys may not begin with a dot.

    `artifact.save` stages into this same directory, and `pathlib.Path.glob` matches leading dots
    where shell globbing does not -- so a scan once read a staging file as a unit and
    `sweep_unusable` deleted it. §8.6 runs workers in parallel over one directory, so that is one
    worker destroying another's in-flight write.
    """
    board = fresh(tmp_path)
    run(board, stop_after=2)
    in_flight = tmp_path / '.board_002.npz.9999.writing.npz'
    in_flight.write_bytes(b'another worker is writing this right now')

    assert board.completed() == UNITS[:2], 'a staging file is not a unit'
    assert board.sweep_unusable() == (), 'and must never be swept'
    assert in_flight.exists(), "another worker's write was deleted"


def test_a_key_beginning_with_a_dot_is_refused(tmp_path):
    board = fresh(tmp_path)
    for bad in ('.hidden', '.board_000'):
        with pytest.raises(ValueError, match='not a usable unit key'):
            board.done(bad)
