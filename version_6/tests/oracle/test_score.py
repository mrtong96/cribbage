"""
The sampled oracle, and its independence (M1, DESIGN.md §7.1, §4.5 rule 3).

Two things are checked here. That the sampling machinery is honest -- intervals that contain what
they should, stay inside `[0, 1]`, and narrow as the sample grows. And that the sampled half agrees
with the exact half where both can answer, which is the only check that validates the oracle
against itself rather than against the thing it exists to judge.

The import test is the layering rule written as a test until M2's linter exists.
"""
import pathlib
import re

import pytest

from version_6.src.oracle import exact, score
from version_6.src.rules import cards, show
from version_6.src.rules.size import MINI, STANDARD


def test_a_deal_is_well_formed_and_reproducible():
    got = list(score.deals(STANDARD, 50, seed=3))
    assert got == list(score.deals(STANDARD, 50, seed=3)), 'the same seed deals the same cards'
    assert got != list(score.deals(STANDARD, 50, seed=4))
    for pone, dealer, starter in got:
        cards_dealt = list(pone) + list(dealer) + [starter]
        assert len(set(cards_dealt)) == len(cards_dealt), 'no card is dealt twice'
        assert all(0 <= card < STANDARD.deck for card in cards_dealt)
        assert len(pone) == len(dealer) == STANDARD.dealt


def test_an_interval_stays_inside_zero_and_one():
    for hits, n in ((0, 10), (10, 10), (1, 1000), (999, 1000)):
        low, high = score.wilson(hits, n)
        assert 0.0 <= low <= high <= 1.0


def test_an_interval_narrows_as_the_sample_grows():
    wide = score.wilson(50, 100)
    tight = score.wilson(50_000, 100_000)
    assert (tight[1] - tight[0]) < (wide[1] - wide[0]) / 10


def test_observed_reports_an_interval_rather_than_a_point():
    got = score.Observed(hits=5, n=1000, points=12.0)
    assert got.rate == pytest.approx(0.005)
    assert got.agrees_with(0.005) and not got.agrees_with(0.05)
    assert got.mean_points == pytest.approx(0.012)


@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_the_sampled_half_agrees_with_the_exact_half(size):
    """
    The flush rate, measured two ways. The sample must contain the enumeration's answer.

    This is the oracle checking itself: if the sampled machinery and the exhaustive machinery
    disagree about a number neither needs a model to compute, the oracle is not yet believable.
    """
    want = exact.flush_rate(size, size.kept)

    def measure(pone, dealer, starter):
        keep = pone[:size.kept]
        return len({card % size.suits for card in keep}) == 1, 0.0

    got = score.observe(size, 40_000, measure, seed=11)
    assert got.agrees_with(want), f'{got} does not contain {want:.6f}'


def test_the_sampled_mean_show_agrees_with_the_exact_one():
    """A keep whose exact mean the exhaustive half can state, measured over real starters."""
    keep = cards.hand('5C 5D 5S JH', STANDARD)
    want = exact.mean_show(STANDARD, keep)

    def measure(pone, dealer, starter):
        if starter in keep:
            return False, want
        return True, show.score(keep, starter, STANDARD)

    got = score.observe(STANDARD, 20_000, measure, seed=5)
    assert abs(got.mean_points - want) < 0.2, f'{got.mean_points:.4f} against {want:.4f}'


def test_decides_in_one_hand_uses_a_bound_rather_than_an_observation():
    """
    It must never call a reachable board safe, which is the direction that matters.

    The bound is loose, so it calls boards close that a tighter one would not; a test that pinned
    the loose answer would have to be rewritten the moment the bound improved, so it asserts the
    property instead.
    """
    assert score.decides_in_one_hand(STANDARD, (120, 0)), 'one point from home is decided'
    assert exact.most_in_one_hand(STANDARD) >= 29 + 29, 'at least a perfect hand and a perfect crib'
    far = (0, 0)
    room = exact.most_in_one_hand(STANDARD)
    assert score.decides_in_one_hand(STANDARD, far) == (room >= STANDARD.target)


def test_the_oracle_imports_nothing_from_the_model():
    """
    §4.5 rule 3, as a test until M2's linter exists.

    The independence is from the **model**, not from the rules: §6.5 leaves no second implementation
    of the rules to be independent of, so `jit` is allowed and `model` is not. version_5 claimed the
    stricter form in its table and broke it in its own `oracle/score.py`, which is why the rule
    worth enforcing is the narrow one it actually kept.
    """
    root = pathlib.Path(__file__).resolve().parents[2] / 'src' / 'oracle'
    allowed = {'rules', 'game', 'jit', 'oracle'}
    for source in root.rglob('*.py'):
        for package in re.findall(r'from version_6\.src\.(\w+)', source.read_text()):
            assert package in allowed, f'{source.name} imports {package}, which rule 3 forbids'
