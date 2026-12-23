"""
Artifacts (DESIGN.md §6.7).

M6 is accepted on two properties: **an artifact refuses to load against a changed digest**, and
**a killed run resumes without re-solving**. The first is here; the second is in `test_checkpoint`.

Both of version_4's failures are represented, because each is the reason for a mechanism:

  * a strategy keyed on node index against a renumbered tree -- answered every lookup with another
    position's move, so the digest is checked on load;
  * a shelf of policies stored without their values -- could not be resumed from at all, so an
    artifact declares what it provides and a caller declares what it requires.

Neither failure raises on its own. That is what makes them worth testing: the thing being prevented
is a plausible wrong answer, not a crash.
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from version_5.src.rules.size import MINI, STANDARD, Size
from version_5.src.store import artifact


def _staging(root):
    """
    Any in-flight staging file left behind.

    Looks at every entry rather than globbing: staging names begin with a dot so that a directory
    scan cannot mistake one for a unit, and a glob would skip them for the same reason -- which
    would make this assertion pass without checking anything.
    """
    return [path.name for path in pathlib.Path(root).iterdir() if '.writing' in path.name]


def arrays():
    return {'values': np.arange(10, dtype=np.int64),
            'policy': np.ones((3, 4), dtype=np.float32)}


def write(path, **kwargs):
    kwargs.setdefault('generator', 'test')
    kwargs.setdefault('keyed_to', artifact.digest_of(STANDARD))
    return artifact.save(path, arrays(), **kwargs)


# --- the digest is stable, which is the precondition for all of it -------------------------------

def test_a_digest_is_stable_across_processes():
    """
    Not `hash()`. Python salts string hashing per process, so an artifact keyed on it would refuse
    to load in the run after the one that wrote it -- which looks exactly like a real staleness.
    """
    script = ('import sys; sys.path.insert(0, ".");'
              'from version_5.src.store.artifact import digest_of;'
              'from version_5.src.rules.size import STANDARD;'
              'print(digest_of(STANDARD, (1, 2, 3), {"a": 1}))')
    got = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
    assert got.stdout.strip() == artifact.digest_of(STANDARD, (1, 2, 3), {'a': 1})


def test_equal_values_digest_equally_and_different_ones_do_not():
    assert artifact.digest_of(STANDARD) == artifact.digest_of(Size())
    assert artifact.digest_of(STANDARD) != artifact.digest_of(MINI)
    assert artifact.digest_of({'a': 1, 'b': 2}) == artifact.digest_of({'b': 2, 'a': 1})
    assert artifact.digest_of((1, 2)) != artifact.digest_of((2, 1))


def test_an_array_digests_by_its_bytes_shape_and_dtype():
    """§6.7's renumbered tree is an array, so digesting one properly is the mechanism itself."""
    flat = np.arange(6, dtype=np.int64)
    assert artifact.digest_of(flat) == artifact.digest_of(np.arange(6, dtype=np.int64))
    assert artifact.digest_of(flat) != artifact.digest_of(flat.reshape(2, 3)), 'shape counts'
    assert artifact.digest_of(flat) != artifact.digest_of(flat.astype(np.int32)), 'dtype counts'
    changed = flat.copy()
    changed[3] = 99
    assert artifact.digest_of(flat) != artifact.digest_of(changed)


def test_something_with_no_canonical_form_is_refused_rather_than_digested_weakly():
    with pytest.raises(TypeError, match='no canonical form'):
        artifact.digest_of(object())


# --- M6's first acceptance: a changed digest is refused -------------------------------------------

def test_an_artifact_refuses_to_load_against_a_changed_digest(tmp_path):
    """
    The milestone's stated property. The failure being prevented answers every lookup with another
    key's value and reports nothing, so the refusal has to be the default rather than a check a
    caller opts into.
    """
    path = tmp_path / 'model.npz'
    write(path, keyed_to=artifact.digest_of(STANDARD))

    got = artifact.load(path, keyed_to=artifact.digest_of(STANDARD))
    assert list(got['values']) == list(range(10))

    with pytest.raises(artifact.StaleArtifact, match='Regenerate it'):
        artifact.load(path, keyed_to=artifact.digest_of(MINI))


def test_loading_without_a_digest_is_possible_but_deliberate(tmp_path):
    """Reading an artifact unchecked has to be something a caller says, not something it omits."""
    path = tmp_path / 'model.npz'
    write(path)
    assert artifact.load(path).provides == ('policy', 'values')


def test_a_format_change_is_refused_too(tmp_path):
    path = tmp_path / 'model.npz'
    write(path)
    original = artifact.FORMAT
    try:
        artifact.FORMAT = original + 1
        with pytest.raises(artifact.StaleArtifact, match='format'):
            artifact.load(path)
    finally:
        artifact.FORMAT = original


# --- version_4's shelf-without-values --------------------------------------------------------------

def test_an_artifact_that_cannot_be_resumed_from_fails_at_the_load(tmp_path):
    """
    §6.7's second failure. version_4 stored policies without their values, and the boards below read
    their successors out of a stale surface with nothing noticing -- thousands of boards after the
    point where it could have been caught.
    """
    path = tmp_path / 'shelf.npz'
    artifact.save(path, {'policy': np.ones(4)}, generator='sweep',
                  keyed_to=artifact.digest_of(STANDARD))

    artifact.load(path, requires=('policy',))
    with pytest.raises(artifact.IncompleteArtifact, match='values'):
        artifact.load(path, requires=('policy', 'values'))


def test_an_artifact_records_what_it_provides(tmp_path):
    path = tmp_path / 'model.npz'
    got = write(path)
    assert got.provides == ('policy', 'values')
    assert artifact.load(path).provenance['provides'] == ['policy', 'values']


def test_an_artifact_with_no_arrays_is_refused(tmp_path):
    with pytest.raises(ValueError, match='carries nothing'):
        artifact.save(tmp_path / 'empty.npz', {}, generator='t', keyed_to='x')


# --- provenance ------------------------------------------------------------------------------------

def test_provenance_carries_what_a_rerun_needs_to_reproduce_it(tmp_path):
    """§6.7's determinism note: a board must re-solve bit-identically, which needs the seed kept."""
    path = tmp_path / 'model.npz'
    write(path, generator='pegging.train', seed=17, samples=1_000_000,
          extra={'policy': 'fallback-v2'})
    got = artifact.load(path).provenance
    assert got['generator'] == 'pegging.train'
    assert got['seed'] == 17 and got['samples'] == 1_000_000
    assert got['policy'] == 'fallback-v2'
    assert got['created']


def test_the_metadata_name_is_reserved(tmp_path):
    with pytest.raises(ValueError, match='reserved'):
        artifact.save(tmp_path / 'x.npz', {'__meta__': np.zeros(1)}, generator='t', keyed_to='x')


def test_a_file_without_metadata_is_refused_rather_than_guessed_at(tmp_path):
    path = tmp_path / 'bare.npz'
    np.savez(path, values=np.arange(4))
    with pytest.raises(artifact.IncompleteArtifact, match='no metadata'):
        artifact.load(path)


# --- atomicity ---------------------------------------------------------------------------------------

def test_a_failed_write_leaves_the_previous_artifact_intact(tmp_path):
    """
    The kill-during-write case. A half-written file that loads as a short artifact is the same
    silent-wrong-answer shape the digest exists to prevent, so the rename has to be the only moment
    the file changes.
    """
    path = tmp_path / 'model.npz'
    write(path, extra={'generation': 1})

    class Unwritable:
        """Raises once numpy starts serialising it, i.e. mid-write."""
        def __array__(self, *args, **kwargs):
            raise RuntimeError('killed mid-write')

    with pytest.raises(Exception):
        artifact.save(path, {'values': Unwritable()}, generator='t',
                      keyed_to=artifact.digest_of(STANDARD))

    survived = artifact.load(path, keyed_to=artifact.digest_of(STANDARD))
    assert survived.provenance['generation'] == 1, 'the old artifact must still be there'
    assert list(survived['values']) == list(range(10))
    assert not _staging(tmp_path), 'the staging file was not cleaned up'


# --- cached ------------------------------------------------------------------------------------------

def test_cached_builds_once_and_reuses_after(tmp_path):
    path = tmp_path / 'c.npz'
    calls = []

    def build():
        calls.append(1)
        return {'values': np.arange(5, dtype=np.int64)}

    for _ in range(3):
        got = artifact.cached(path, build, generator='t', keyed_to=artifact.digest_of(STANDARD))
        assert list(got['values']) == list(range(5))
    assert len(calls) == 1, 'the generator ran more than once'


def test_cached_rebuilds_rather_than_raising_when_the_digest_moves(tmp_path):
    """
    The difference between `cached` and `load`. A caller reaching for `cached` is saying it can
    regenerate, so the right answer to a changed digest is to regenerate; a caller that cannot
    should use `load` and get the refusal.
    """
    path = tmp_path / 'c.npz'
    calls = []

    def build():
        calls.append(1)
        return {'values': np.arange(5, dtype=np.int64)}

    artifact.cached(path, build, generator='t', keyed_to=artifact.digest_of(STANDARD))
    artifact.cached(path, build, generator='t', keyed_to=artifact.digest_of(MINI))
    assert len(calls) == 2

    got = artifact.load(path)
    assert got.provenance['keyed_to'] == artifact.digest_of(MINI), 'the new one was stored'


def test_cached_rebuilds_when_the_stored_one_cannot_be_resumed_from(tmp_path):
    path = tmp_path / 'c.npz'
    artifact.save(path, {'policy': np.ones(3)}, generator='t', keyed_to=artifact.digest_of(STANDARD))
    got = artifact.cached(path, lambda: {'policy': np.ones(3), 'values': np.zeros(3)},
                          generator='t', keyed_to=artifact.digest_of(STANDARD),
                          requires=('policy', 'values'))
    assert got.provides == ('policy', 'values')


def test_cached_can_be_forced_to_rebuild(tmp_path):
    path = tmp_path / 'c.npz'
    artifact.cached(path, lambda: {'values': np.zeros(2)}, generator='t', keyed_to='k')
    got = artifact.cached(path, lambda: {'values': np.ones(2)}, generator='t', keyed_to='k',
                          rebuild=True)
    assert list(got['values']) == [1, 1]


def test_a_corrupt_file_is_rebuilt_rather_than_raised_on(tmp_path):
    path = tmp_path / 'c.npz'
    path.write_bytes(b'not an npz at all')
    got = artifact.cached(path, lambda: {'values': np.arange(3, dtype=np.int64)},
                          generator='t', keyed_to='k')
    assert list(got['values']) == [0, 1, 2]


# --- it round-trips real data ----------------------------------------------------------------------

def test_arrays_come_back_with_their_dtypes_and_shapes(tmp_path):
    path = tmp_path / 'r.npz'
    original = {'a': np.arange(6, dtype=np.int32).reshape(2, 3),
                'b': np.linspace(0, 1, 5).astype(np.float32),
                'c': np.array([True, False])}
    artifact.save(path, original, generator='t', keyed_to='k')
    got = artifact.load(path)
    for name, value in original.items():
        assert got[name].dtype == value.dtype
        assert got[name].shape == value.shape
        assert np.array_equal(got[name], value)


def test_the_metadata_is_readable_without_this_module(tmp_path):
    """A stored constant nobody can inspect is one nobody can check (§6.7)."""
    path = tmp_path / 'r.npz'
    write(path, generator='readable')
    with np.load(path, allow_pickle=False) as handle:
        assert json.loads(str(handle['__meta__']))['generator'] == 'readable'


# --- deflate, for the artifacts it pays on ------------------------------------------------------

def test_a_compressed_artifact_is_smaller_and_reads_back_the_same(tmp_path):
    """
    §6.7's contract has to be indifferent to how the bytes were stored, or it is two contracts.

    The array here is shaped like the one this exists for: a board's packed play, which is 17.0M
    uint16 over 4,060 nodes at the standard size and 80% zero, because regret matching concentrates
    on a few actions per information set. Stored flat a round file is 91.4 MB; deflated it is 17.5
    MB, which is what makes keeping the play every round affordable across a band.
    """
    mostly_zero = np.zeros(200_000, dtype=np.uint16)
    mostly_zero[::5] = np.arange(40_000, dtype=np.uint16)
    arrays = {'policy': mostly_zero, 'offsets': np.arange(9, dtype=np.int64)}

    flat, packed = tmp_path / 'flat.npz', tmp_path / 'packed.npz'
    artifact.save(flat, arrays, generator='t', keyed_to='k')
    artifact.save(packed, arrays, generator='t', keyed_to='k', compress=True)
    assert packed.stat().st_size < flat.stat().st_size / 2

    for path in (flat, packed):
        got = artifact.load(path, keyed_to='k', requires=('policy', 'offsets'))
        for name, value in arrays.items():
            assert got[name].dtype == value.dtype
            assert np.array_equal(got[name], value)
        assert got.provenance['generator'] == 't'


def test_a_compressed_artifact_is_still_written_atomically(tmp_path):
    """The staging file goes either way, so a kill mid-deflate cannot leave a half unit behind."""
    path = tmp_path / 'r.npz'
    artifact.save(path, {'a': np.arange(4)}, generator='t', keyed_to='k', compress=True)
    assert [one.name for one in tmp_path.iterdir()] == ['r.npz']
