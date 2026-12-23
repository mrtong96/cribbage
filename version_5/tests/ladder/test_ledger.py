"""
A ledger's job is to keep who beat whom, so its orientation is the whole of its correctness.

The failure these cover is one that is invisible in a long series and fatal in a short one: a row
labelled one way round and filled with the other seat's scores. Diluted over six thousand pairs it
moves a rating by a point; over eighty it inverts the matchup.
"""
import pytest

from version_5.src.ladder import ledger as ledgermod, rate


def series(first, second, scores):
    return rate.Series(first, second, tuple(scores))


def test_first_add_keeps_the_orientation_it_was_played_in():
    got = ledgermod.Ledger()
    got.add(series('hero', 'villain', [1.0, 1.0, 1.0]), seed=0)
    assert got.rows[('hero', 'villain')]['scores'] == [1.0, 1.0, 1.0]


def test_a_second_add_the_same_way_round_appends_unchanged():
    got = ledgermod.Ledger()
    got.add(series('hero', 'villain', [1.0, 1.0]), seed=0)
    got.add(series('hero', 'villain', [1.0]), seed=2)
    assert got.rows[('hero', 'villain')]['scores'] == [1.0, 1.0, 1.0]


def test_a_second_add_the_other_way_round_is_flipped_to_the_stored_orientation():
    got = ledgermod.Ledger()
    got.add(series('hero', 'villain', [1.0, 1.0]), seed=0)
    got.add(series('villain', 'hero', [0.0, 0.25]), seed=2)
    assert got.rows[('hero', 'villain')]['scores'] == [1.0, 1.0, 1.0, 0.75]


def test_one_sided_matchups_stay_one_sided_however_the_adds_are_ordered():
    # the regression: alternating orientations used to average a shutout to a coin flip
    straight, crossed = ledgermod.Ledger(), ledgermod.Ledger()
    for at in range(6):
        straight.add(series('hero', 'villain', [1.0] * 10), seed=10 * at)
    for at in range(6):
        if at % 2:
            crossed.add(series('villain', 'hero', [0.0] * 10), seed=10 * at)
        else:
            crossed.add(series('hero', 'villain', [1.0] * 10), seed=10 * at)
    assert straight.rows[('hero', 'villain')]['scores'] == \
        crossed.rows[('hero', 'villain')]['scores']
    assert set(crossed.rows[('hero', 'villain')]['scores']) == {1.0}


def test_splits_are_unchanged_by_a_flip():
    got = ledgermod.Ledger()
    got.add(series('hero', 'villain', [0.5]), seed=0)
    got.add(series('villain', 'hero', [0.5]), seed=1)
    assert got.rows[('hero', 'villain')]['scores'] == [0.5, 0.5]


def test_pairs_and_next_seed_read_either_orientation():
    got = ledgermod.Ledger()
    got.add(series('hero', 'villain', [1.0, 0.0, 0.5]), seed=40)
    assert got.pairs('hero', 'villain') == got.pairs('villain', 'hero') == 3
    assert got.next_seed('hero', 'villain', 0) == got.next_seed('villain', 'hero', 0) == 43


def test_next_seed_falls_back_for_a_matchup_never_played():
    assert ledgermod.Ledger().next_seed('hero', 'villain', 17) == 17


def test_a_round_trip_through_a_file_preserves_orientation(tmp_path):
    path = tmp_path / 'field.jsonl'
    got = ledgermod.Ledger(path)
    got.add(series('hero', 'villain', [1.0, 1.0]), seed=0)
    got.add(series('other', 'hero', [0.0]), seed=0)
    got.save()

    back = ledgermod.Ledger(path)
    assert back.rows == got.rows
    assert back.total == 3
    # and an add after the reload still lands the right way round
    back.add(series('villain', 'hero', [0.0]), seed=2)
    assert back.rows[('hero', 'villain')]['scores'] == [1.0, 1.0, 1.0]


def test_series_are_handed_to_the_fit_in_the_stored_orientation():
    got = ledgermod.Ledger()
    got.add(series('hero', 'villain', [1.0, 1.0]), seed=0)
    got.add(series('villain', 'other', [1.0]), seed=0)
    assert [(one.first, one.second, one.scores) for one in got.series()] == [
        ('hero', 'villain', (1.0, 1.0)), ('villain', 'other', (1.0,))]


@pytest.mark.parametrize('scores', [[1.0], [0.0], [0.5], [0.25, 0.75]])
def test_a_flip_is_its_own_inverse(scores):
    straight, crossed = ledgermod.Ledger(), ledgermod.Ledger()
    straight.add(series('hero', 'villain', scores), seed=0)
    crossed.add(series('hero', 'villain', [0.0]), seed=0)
    crossed.add(series('villain', 'hero', [1.0 - one for one in scores]), seed=1)
    assert crossed.rows[('hero', 'villain')]['scores'][1:] == \
        straight.rows[('hero', 'villain')]['scores']
