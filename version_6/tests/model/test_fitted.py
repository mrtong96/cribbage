"""
A converged model, written and read back (M14, DESIGN.md §4.3k, §6.7).

The claims, in order of how quietly each one fails:

  * **what comes back is what went in**, array for array, including the sparse half;
  * **a file read under the wrong structure is refused**, because the alternative is a policy
    indexing another enumeration's offsets and answering every lookup with another node's answer;
  * **counts and not tables**, which is what lets a stored run be continued rather than restarted;
  * **the average strategy and not the last iterate**, which §4.3k measures as a real difference
    and which no round trip would catch, since both are arrays of the right shape.
"""
import itertools

import numpy as np
import pytest

from version_6.src.model import alternate, fitted, solver
from version_6.src.rules.cards import deck_of
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import CRAMPED, MINI
from version_6.src.store import artifact

ROUNDS, STEPS, SWEPT = 2, 12, 60


@pytest.fixture(scope='module')
def run():
    """One short loop at `CRAMPED`, and a solve against the policy it converged to."""
    size = CRAMPED
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(5)
    hands = [every[int(i)] for i in rng.choice(len(every), SWEPT, replace=False)]

    window = alternate.window_of(size, 5)
    got = alternate.alternate(size, rounds=ROUNDS, steps=STEPS, hands=hands, window=window)
    flat, tabulate = window
    prior = alternate.priors_of({seat: got[-1].tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    solve = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
    for _ in range(STEPS):
        solve.iterate()
    return size, got[-1], solve


@pytest.fixture(scope='module')
def model(run):
    size, got, solve = run
    return fitted.of_round('ev-test', size, got, solve, rounds=ROUNDS, steps=STEPS, swept=SWEPT)


def test_a_model_comes_back_array_for_array(model, tmp_path_factory):
    """
    The round trip, including the sparse half, which is three arrays and a shape rather than one.

    `from_six` is 0.14% occupied at `STANDARD` (§4.3h), so it is stored as what it already is --
    and a CSR that came back as a different shape or with its indices read as its data would
    still contract against a belief and simply answer wrongly.
    """
    where = tmp_path_factory.mktemp('fitted') / 'model.npz'
    fitted.save(model, where)
    back = fitted.load(where, model.size)

    assert back.name == model.name == 'ev-test'
    assert (back.rounds, back.steps, back.swept) == (ROUNDS, STEPS, SWEPT)
    assert np.array_equal(back.sigma, model.sigma)
    assert np.array_equal(back.pairs, model.pairs)
    for slot in (PONE, DEALER):
        assert np.array_equal(back.axes[slot], model.axes[slot])
        mine, theirs = model.counts[slot], back.counts[slot]
        assert np.array_equal(mine.cond, theirs.cond)
        assert np.array_equal(mine.tossed, theirs.tossed)
        assert np.array_equal(mine.pair, theirs.pair)
        assert np.array_equal(mine.kept, theirs.kept)
        assert mine.reps == theirs.reps, 'a class the sweep never reached is None, not an empty keep'
        assert (mine.from_six != theirs.from_six).nnz == 0
        assert mine.from_six.shape == theirs.from_six.shape


def test_the_tables_a_loaded_model_serves_are_the_ones_it_was_saved_with(model, tmp_path):
    """
    Normalising is a reading of the counts, so it has to survive the trip rather than be stored.

    `keeps` is the one the play reads back as its prior (§4.3k), so if the counts came back
    rescaled or transposed this is where a solve would quietly start from the wrong distribution.
    """
    fitted.save(model, tmp_path / 'model.npz')
    back = fitted.load(tmp_path / 'model.npz', model.size)
    for slot in (PONE, DEALER):
        assert np.allclose(back.tables[slot].keeps, model.tables[slot].keeps)
        assert np.allclose(back.tables[slot].thrown, model.tables[slot].thrown)
        assert np.allclose(back.tables[slot].lift, model.tables[slot].lift)


def test_counts_and_not_tables_is_what_lets_a_run_be_continued(model, tmp_path):
    """
    **The reason the raw sweep is what is stored.** A conditional cannot be mixed into another
    round -- normalising threw away the mass each row was conditioned on -- so a file holding
    tables would be a model that can be served and never improved, and a run killed at round
    seven would start again at round zero.

    Blending through disk is the same arithmetic as blending without it, which is the property
    that makes a resumed run and an uninterrupted one the same run.
    """
    fitted.save(model, tmp_path / 'model.npz')
    back = fitted.load(tmp_path / 'model.npz', model.size)
    here = model.counts[PONE].blend(model.counts[DEALER], 0.25)
    there = back.counts[PONE].blend(back.counts[DEALER], 0.25)
    assert np.allclose(here.cond, there.cond)
    assert np.allclose(here.keeps, there.keeps)


def test_a_file_is_refused_where_it_would_index_another_enumeration(model, tmp_path):
    """
    §6.7's failure, which is the whole reason there is a digest: every position in `sigma` is an
    offset into one particular walk of the window, so a file read against another one is not
    wrong in a way anything notices -- it answers each lookup with a different node's answer.
    """
    fitted.save(model, tmp_path / 'model.npz')
    with pytest.raises(artifact.StaleArtifact):
        fitted.load(tmp_path / 'model.npz', MINI)
    with pytest.raises(artifact.StaleArtifact):
        fitted.load(tmp_path / 'model.npz', model.size, plies=4)


def test_a_file_is_refused_where_it_would_be_read_under_another_objective(model, tmp_path):
    """
    `pairs` is a value under an objective and a board (§4.3c), so reading the EV model as though
    it were a board model prices crossings that were never solved for -- and does it with numbers
    of exactly the right shape. Neither is stored, so this is the only thing standing in the way.
    """
    wide = 2 * model.size.target
    done = np.zeros((wide, wide))
    done[model.size.target:, :] = 1.0

    fitted.save(model, tmp_path / 'model.npz')
    with pytest.raises(artifact.StaleArtifact):
        fitted.load(tmp_path / 'model.npz', model.size, board=(118, 118))
    with pytest.raises(artifact.StaleArtifact):
        fitted.load(tmp_path / 'model.npz', model.size, table=done)


def test_an_older_packing_is_refused_rather_than_read_into_the_wrong_fields(model, tmp_path):
    """A reader that understands one layout and meets another must stop, not reinterpret."""
    arrays = fitted._packed(model)
    artifact.save(tmp_path / 'old.npz', arrays, generator='model.fitted/0',
                  keyed_to=model.keyed_to(), provides=tuple(sorted(arrays)))
    with pytest.raises(artifact.StaleArtifact):
        fitted.load(tmp_path / 'old.npz', model.size)


def test_a_truncated_file_is_incomplete_rather_than_half_a_model(model, tmp_path):
    """Every array is required, because a model missing one seat is not a weaker model."""
    arrays = fitted._packed(model)
    arrays.pop('dealer_cond')
    artifact.save(tmp_path / 'short.npz', arrays, generator=fitted._GENERATOR,
                  keyed_to=model.keyed_to())
    with pytest.raises(artifact.IncompleteArtifact):
        fitted.load(tmp_path / 'short.npz', model.size)


def test_what_is_stored_is_the_average_strategy_and_not_the_last_iterate(run):
    """
    **The one field no round trip could check**, since both readings are arrays of one shape.

    §4.3k measures the difference: held at one prior and solved at five step counts, the last
    iterate wanders over a spread of 0.044 that does not shrink while the average settles over
    0.011 that does. A model stored off the iterate would be a policy the loop never valued, and
    the only sign of it would be a rating nobody could explain.
    """
    size, got, solve = run
    solve.iterate()
    iterate = np.array(solve.sigma, copy=True)
    stored = fitted.of_round('after', size, got, solve, rounds=ROUNDS, steps=STEPS)
    assert not np.allclose(stored.sigma, iterate), 'the average is not the iterate it followed'
    assert np.allclose(stored.sigma, solve.sigma), 'and it is what the values were read off'


def test_the_stored_axis_is_the_one_a_fresh_layout_derives(model):
    """
    The one derived thing carried rather than recomputed, so drift is checked rather than assumed.

    It is carried because deriving it at `STANDARD` means building 752,070 nodes for two arrays
    of 1,820 numbers, which a reader wanting only the discard should not have to pay.
    """
    flat = solver.Flat(solver.Layout(model.size, model.plies))
    for slot in (PONE, DEALER):
        assert np.array_equal(model.axes[slot], flat.root_class[slot])
