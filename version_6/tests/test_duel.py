"""
One matchup at maximum power, with no field and no fit (M14, DESIGN.md §4.6, §7).

`tools/duel.py` exists because a pooled rating and a raw record can disagree, and in the fidelity
grid they did -- in sign. The field placed round one of the alternation `+7.19 +/- 2.63` above
round eight; 20,000 pairs of those two alone returned `0.4938 +/- 0.0013` the other way, and the
lattice agreed at 0.4928. A ladder shrinks an edge toward what the rest of the field says, which
is what makes a rating generalise and exactly what a surprising result needs ruled out.

So what is pinned here is that the tool reports **the record** and nothing modelled:

  * the sigma it quotes is binomial over *decisive* pairs, not over pairs played -- with 87% of
    pairs splitting, the second is wrong by a factor of three and wrong in the direction that
    makes a null look significant;
  * the shards tile the seed range exactly, so a sharded run is the contiguous run it claims to
    be and stays reproducible from the two numbers printed beside it.

The symmetry control is a property of `ladder/pairs.py` and is tested there; what is checked here
is that this tool refuses the degenerate duel that would silently pass it.
"""
import math
import sys

import pytest

from version_6.tools import duel


def test_shards_tile_the_seed_range_exactly():
    """
    **A sharded run has to be the contiguous run it reports.** `pairs.observe` walks
    `seed, seed + 1, ...`, so shards that overlap replay decks -- which does not fail, it
    quietly correlates evidence the fit will treat as independent.
    """
    for many, parts in ((20_000, 8), (97, 5), (3, 8), (1, 1)):
        cuts = duel._split(many, parts)
        assert sum(hi - lo for lo, hi in cuts) == many
        assert [lo for lo, _ in cuts] == sorted(lo for lo, _ in cuts)
        for (_, hi), (lo, _) in zip(cuts, cuts[1:]):
            assert hi == lo, 'a gap replays no decks but a lap replays some'


def test_the_record_counts_decisive_pairs_and_not_pairs_played():
    """
    **The one statistic this tool exists to get right.** Two strong bots split most of what they
    play, and a split carries no information about which is better. Sigma over pairs played would
    read 228 pairs as 228 trials when 199 of them said nothing.
    """
    scores = [1.0] * 19 + [0.0] * 10 + [0.5] * 199
    got = duel._record(scores)
    assert '19-10 in decisive pairs' in got
    assert '199 split of 228' in got

    #: 19 of 29 is +1.67 sigma; over 228 trials the same record would read +1.19, and the gap is
    #: the whole reason `Observation.error` is empirical rather than binomial (§9.3)
    assert '+1.67 sigma' in got
    honest = (19 - 29 / 2) / math.sqrt(29 * 0.25)
    assert honest == pytest.approx(1.671, abs=5e-3)


def test_an_even_record_is_reported_as_even():
    """A tool that cannot say "no difference" is not a measurement of one."""
    got = duel._record([1.0] * 50 + [0.0] * 50 + [0.5] * 400)
    assert '50-50 in decisive pairs' in got
    assert '+0.00 sigma' in got


def test_a_record_of_nothing_but_splits_does_not_divide_by_zero():
    """
    Two copies of one deterministic rung split every pair, which is the symmetry control and is
    the most likely thing anybody points this at by accident.
    """
    got = duel._record([0.5] * 64)
    assert '0-0 in decisive pairs' in got
    assert 'nan' in got


def test_the_hero_cannot_duel_itself():
    """
    **The degenerate duel passes every check and measures nothing.** A rung against itself scores
    exactly 0.5 by construction (§4.6), so it would report a clean null with a clean control and
    look like evidence of no difference between two models. It is `--control`, and naming it as
    the matchup is refused rather than run.
    """
    was = sys.argv
    sys.argv = ['duel.py', 'runs/standard-r01.npz', 'runs/standard-r01.npz']
    try:
        with pytest.raises(SystemExit, match='--control'):
            duel.main()
    finally:
        sys.argv = was


def test_a_fixed_rung_needs_no_artifact_and_an_artifact_is_named_by_its_file():
    """
    `uniform` and `greedy` are built rather than loaded, so a duel against a baseline needs no
    path -- and everything else is keyed by file stem, which is what `_install` checks the
    artifact's own name against.
    """
    assert set(duel.FIXED) == {'uniform', 'greedy'}
    for name, make in duel.FIXED.items():
        assert make().name == name


def test_the_implied_elo_is_read_off_the_edge_alone():
    """
    **The number a reader compares against the ladder's.** It is the inverse of the same logistic
    `ladder/rate.py` fits, applied to this edge and nothing else, so a gap between the two is the
    pooling and not a different convention.
    """
    from version_6.src.ladder import rate
    for elo in (-40.0, -7.19, 0.0, 13.7, 120.0):
        score = rate._expected(elo)
        back = -400 * math.log10(1.0 / score - 1.0)
        assert back == pytest.approx(elo, abs=1e-6)

    #: the measured edge at 20,000 pairs: 0.4938 is -4.34 Elo, against the field's pooled +7.19,
    #: which is the disagreement this tool was built to resolve and did (§7)
    assert -400 * math.log10(1.0 / 0.4938 - 1.0) == pytest.approx(-4.31, abs=0.05)
