"""
Artifacts, checkpoints and the process guard (M5, DESIGN.md §6.7, §4.5).

Three properties, each given a mechanism rather than a convention: an artifact refuses a changed
digest, a killed run resumes from what it finished, and a nested pool runs serial **and says so**.

That last one is version_5's defect written as a test. Its guard made every parallel call run in one
process, and because serial is a legal answer rather than a wrong one, nothing reported it -- the
run was slow instead of broken, and no assertion anywhere could see it.
"""
import multiprocessing as mp
import warnings

import numpy as np
import pytest

from version_6.src.rules.size import MINI, STANDARD
from version_6.src.store import artifact, checkpoint, parallel


def test_a_digest_does_not_depend_on_dict_order():
    assert (artifact.digest_of({'a': 1, 'b': 2}, STANDARD)
            == artifact.digest_of({'b': 2, 'a': 1}, STANDARD))


def test_a_digest_separates_things_that_differ():
    assert artifact.digest_of(STANDARD) != artifact.digest_of(MINI)
    assert artifact.digest_of(np.arange(4)) != artifact.digest_of(np.arange(5))
    assert artifact.digest_of(np.arange(4)) != artifact.digest_of(np.arange(4) * 1.0), \
        'the dtype is part of what an array is'
    assert artifact.digest_of('1') != artifact.digest_of(1), 'and so is the type of a scalar'


def test_a_digest_is_stable_across_processes():
    """
    Not `hash`, which is randomized per process for strings.

    A digest that changes between runs turns the cache off and nobody notices except the clock.
    """
    with mp.get_context('spawn').Pool(1) as pool:
        elsewhere = pool.apply(_digest_in_a_child, ('cribbage',))
    assert elsewhere == artifact.digest_of('cribbage')


def _digest_in_a_child(text):
    from version_6.src.store import artifact as other
    return other.digest_of(text)


def test_a_key_with_an_address_in_it_is_refused():
    """A digest built from a `repr` holding an address is different every run, silently."""
    with pytest.raises(ValueError, match='address'):
        artifact.digest_of(object())


def test_an_artifact_round_trips(tmp_path):
    key = artifact.digest_of('inputs')
    artifact.save(tmp_path / 'one.npz', {'x': np.arange(4), 'y': np.ones(3)},
                  generator='t', keyed_to=key, provides=('x', 'y'))
    got = artifact.load(tmp_path / 'one.npz', generator='t', keyed_to=key, requires=('x', 'y'))
    assert got.arrays['x'].tolist() == [0, 1, 2, 3]
    assert got.keyed_to == key and got.generator == 't'
    assert got.provides('x', 'y') and not got.provides('z')


def test_a_changed_digest_is_refused(tmp_path):
    """The mechanism against a table keyed on positions outliving the enumeration it was built on."""
    artifact.save(tmp_path / 'one.npz', {'x': np.arange(4)},
                  generator='t', keyed_to=artifact.digest_of('before'))
    with pytest.raises(artifact.StaleArtifact, match='keyed to'):
        artifact.load(tmp_path / 'one.npz', keyed_to=artifact.digest_of('after'))


def test_a_different_generator_is_refused(tmp_path):
    artifact.save(tmp_path / 'one.npz', {'x': np.arange(4)}, generator='t', keyed_to='k')
    with pytest.raises(artifact.StaleArtifact, match='made by'):
        artifact.load(tmp_path / 'one.npz', generator='other')


def test_a_missing_requirement_is_refused_rather_than_part_returned(tmp_path):
    artifact.save(tmp_path / 'one.npz', {'x': np.arange(4)}, generator='t', keyed_to='k')
    with pytest.raises(artifact.IncompleteArtifact, match='missing'):
        artifact.load(tmp_path / 'one.npz', requires=('x', 'y'))


def test_promising_what_is_not_held_is_refused_at_write(tmp_path):
    with pytest.raises(artifact.IncompleteArtifact):
        artifact.save(tmp_path / 'one.npz', {'x': np.arange(4)},
                      generator='t', keyed_to='k', provides=('x', 'y'))


def test_a_write_leaves_no_staging_behind(tmp_path):
    """A kill mid-write must leave the old file or the new one, never a half of either."""
    artifact.save(tmp_path / 'one.npz', {'x': np.arange(4)}, generator='t', keyed_to='k')
    assert [one.name for one in tmp_path.iterdir()] == ['one.npz']


def test_cached_builds_once_then_reads(tmp_path):
    calls = []

    def made():
        calls.append(1)
        return {'x': np.arange(3)}

    for _ in range(3):
        got = artifact.cached(tmp_path / 'c.npz', made, generator='t',
                              keyed_to='k', requires=('x',))
    assert len(calls) == 1 and got.arrays['x'].tolist() == [0, 1, 2]


def test_cached_rebuilds_when_the_key_moves(tmp_path):
    calls = []

    def made():
        calls.append(1)
        return {'x': np.arange(3)}

    artifact.cached(tmp_path / 'c.npz', made, generator='t', keyed_to='before', requires=('x',))
    artifact.cached(tmp_path / 'c.npz', made, generator='t', keyed_to='after', requires=('x',))
    assert len(calls) == 2, 'a stale artifact is rebuilt rather than raised on'


def test_a_checkpoint_resumes_what_it_finished(tmp_path):
    book = checkpoint.Checkpoint(tmp_path, generator='sweep', keyed_to='k')
    assert book.completed() == ()
    for key in ('board_0_0', 'board_0_1'):
        book.record(key, {'value': np.arange(2)})
    assert book.completed() == ('board_0_0', 'board_0_1')
    assert book.done('board_0_0') and not book.done('board_9_9')
    assert book.restore('board_0_0').arrays['value'].tolist() == [0, 1]
    assert book.progress(('board_0_0', 'board_0_1', 'board_9_9')) == (2, 3)


def test_a_unit_keyed_to_moved_inputs_is_not_done(tmp_path):
    """Reading it because the filename matches is the failure the digest exists to prevent."""
    before = checkpoint.Checkpoint(tmp_path, generator='sweep', keyed_to='before')
    before.record('unit', {'value': np.arange(2)})
    after = checkpoint.Checkpoint(tmp_path, generator='sweep', keyed_to='after')
    assert not after.done('unit')
    assert after.completed() == (), 'and it is not counted as progress either'


def test_discarding_a_unit_makes_it_undone(tmp_path):
    book = checkpoint.Checkpoint(tmp_path, generator='sweep', keyed_to='k')
    book.record('unit', {'value': np.arange(2)})
    assert book.discard('unit') and not book.done('unit')
    assert not book.discard('unit'), 'and discarding twice says there was nothing to discard'


def test_a_unit_key_cannot_escape_the_root(tmp_path):
    book = checkpoint.Checkpoint(tmp_path, generator='sweep', keyed_to='k')
    for bad in ('../escape', 'two words', 'slash/ed'):
        with pytest.raises(ValueError):
            book.record(bad, {'value': np.arange(1)})


def test_the_process_guard_tests_the_parent_rather_than_sys_modules():
    """
    version_5's guard was `'__mp_main__' in sys.modules`, which is true in *every* process.

    It made every parallel call run serial -- measured at two workers taking 65.1 s for work one
    worker did in 33.8 s -- and nothing reported it, because serial is a legal answer.
    """
    import sys
    assert not parallel.nested(), 'the test process is not a worker'
    assert parallel.allowed(2) == 2, 'and so it may have a pool'
    import multiprocessing  # noqa: F401  -- the import is the point
    assert '__mp_main__' in sys.modules, 'which is why that test could never have worked'


def test_a_worker_is_refused_a_pool_of_its_own():
    with mp.get_context('spawn').Pool(1) as pool:
        assert pool.apply(_nested_in_a_child) == (True, 1)


def _nested_in_a_child():
    from version_6.src.store import parallel as other
    return other.nested(), other.allowed(4)


def test_a_degraded_run_says_so():
    """The case version_5 could not see: serial is a legal answer that no assertion catches."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = parallel.allowed(100_000)
    assert got < 100_000
    assert caught and 'rather than' in str(caught[0].message)


def test_asking_for_one_is_not_a_degradation():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert parallel.allowed(1) == 1
    assert not caught, 'a caller that asked for one got what it asked for'


def test_decision_says_why_without_warning():
    count, why = parallel.decision(100_000)
    assert count < 100_000 and 'machine has' in why
