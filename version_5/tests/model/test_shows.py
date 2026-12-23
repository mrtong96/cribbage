"""
§6.3's keep class and the show table it indexes.

Two claims, and both are checked exhaustively rather than sampled: the index is a **bijection** onto
`[0, 3485)`, and the class is **sufficient for the show** -- every one of the 270,725 four-card
holdings agrees with its class. A conditioning error hides comfortably inside sampling noise (§7.3),
and this is precisely the place version_4 had one: it took the play's rank-multiset quotient, used it
for the show, patched the flush back and forgot nobs.

The table is also checked against the oracle's exhaustive mean, which is the strongest statement
available: 4.769152, to the last digit the oracle prints.
"""
from itertools import combinations

import numpy as np
import pytest

from version_5.src.jit import keeps
from version_5.src.jit import show as kernel
from version_5.src.model import shows
from version_5.src.oracle import exact
from version_5.src.rules import show as rules_show
from version_5.src.rules.cards import deck_of, parse
from version_5.src.rules.size import MINI, STANDARD, Size

#: eleven ranks keeps a jack, so nobs is not vacuous, at a quarter of the standard enumeration
JACKED = Size(ranks=11, jack=10)


def indexer(size):
    spec, where, tuples, table = keeps.tables(size)
    rules = kernel.rules_of(size)
    scratch = keeps.scratch_of(size)
    cards = np.zeros(size.kept, dtype=np.int64)

    def index(holding):
        cards[:] = list(holding)
        return int(keeps.index_of(cards, size.kept, rules, spec, where, tuples, table, scratch))
    return index


# --- the class, and §6.3's arithmetic -------------------------------------------------------------

def test_the_class_count_is_the_one_section_six_three_derives():
    """
    **3,485**, and the blocks that make it up. Each row of §6.3's table is a product of binomials
    derived from the game's parameters, so this checks the derivation rather than a measurement.
    """
    assert keeps.count(STANDARD) == 3_485
    spec, where, tuples, width, total = keeps.layout(STANDARD)

    blocks = {}
    for flush in (0, 1):
        for jacks in range(STANDARD.kept + 1):
            got = 0
            for distinct in range(STANDARD.kept + 1):
                row = where[flush, jacks, distinct]
                if row < 0:
                    continue
                nxt = min((int(spec[other, keeps.BASE]) for other in range(len(spec))
                           if spec[other, keeps.BASE] > spec[row, keeps.BASE]), default=total)
                got += nxt - int(spec[row, keeps.BASE])
            if got:
                blocks[(flush, jacks)] = got

    assert blocks == {(0, 0): 1365, (0, 1): 1080, (0, 2): 300, (0, 3): 24, (0, 4): 1,
                      (1, 0): 495, (1, 1): 220}
    assert sum(blocks.values()) == 3_485


def test_a_deck_with_no_jack_has_only_the_rank_and_flush_strata():
    """The rule applying vacuously, not switched off: five ranks give 70 multisets plus 5 flushes."""
    assert keeps.count(MINI) == 75
    assert keeps.count(Size(ranks=13, jack=None)) == 1_820 + 715


@pytest.mark.parametrize('size', [MINI, JACKED, STANDARD])
def test_the_index_is_a_bijection_onto_its_range(size):
    """
    Every holding lands inside `[0, count)` and every class is reached. **Exhaustive**, which is what
    makes the round trip a property of the construction rather than a test obligation (§6.3).
    """
    index = indexer(size)
    hits = np.zeros(keeps.count(size), dtype=np.int64)
    for holding in combinations(deck_of(size), size.kept):
        got = index(holding)
        assert 0 <= got < hits.shape[0], f'{holding} indexed to {got}'
        hits[got] += 1
    assert (hits > 0).all(), f'{int((hits == 0).sum())} classes are never reached'


@pytest.mark.parametrize('size', [MINI, JACKED, STANDARD])
def test_the_class_is_sufficient_for_the_show(size):
    """
    **The claim §6.3 makes and version_4 got wrong.** Two holdings of one class must agree on the
    show against *every* starter, not merely on average -- checked as the exact total over the whole
    deck, so a flush and a nobs that cancelled would still be caught.
    """
    index = indexer(size)
    rules = kernel.rules_of(size)
    counts, ways = kernel.scratch_of(size)
    held = np.zeros(size.deck, dtype=np.int64)
    seen = np.zeros(size.deck, dtype=np.int64)
    cards = np.zeros(size.kept, dtype=np.int64)

    known = {}
    for holding in combinations(deck_of(size), size.kept):
        cards[:] = holding
        got = kernel.against_every_starter(cards, size.kept, rules, False,
                                           counts, ways, held, seen)
        key = index(holding)
        if key in known:
            assert known[key] == got, f'{holding} disagrees with its class {key}'
        else:
            known[key] = got


def test_the_class_separates_a_flush_from_its_unsuited_twin():
    """
    The specific thing the play's quotient cannot see. Same four ranks, one all in a suit and one
    not: the rank multiset calls them equal and the show scores them four apart.
    """
    index = indexer(STANDARD)
    flush = tuple(parse(word, STANDARD) for word in '2S 5S 9S KS'.split())
    plain = tuple(parse(word, STANDARD) for word in '2S 5H 9D KC'.split())
    assert index(flush) != index(plain)

    table = shows.table_for(STANDARD)
    assert table.at(index(flush)) - table.at(index(plain)) == pytest.approx(4.0, abs=0.4)


def test_the_class_separates_two_jacks_by_whose_suit_is_crowded():
    """
    §6.3's nobs statistic, isolated: the same ranks, the same flush bit, and a different chance the
    starter matches the jack held. version_4's class could not express this and lost +0.064 to it.
    """
    index = indexer(STANDARD)
    crowded = tuple(parse(word, STANDARD) for word in 'JS 2S 5S 9H'.split())
    spread = tuple(parse(word, STANDARD) for word in 'JS 2H 5D 9C'.split())
    assert index(crowded) != index(spread)

    table = shows.table_for(STANDARD)
    # three of the crowded holding's cards sit in the jack's suit, leaving fewer starters that can
    # match it, so its nobs is worth strictly less
    assert table.at(crowded := index(crowded)) < table.at(index(spread))


# --- the table ------------------------------------------------------------------------------------

@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_the_table_reproduces_the_oracles_exhaustive_mean(size):
    """
    **The strongest statement available.** Weighted by how many holdings each class holds, the table
    must give exactly the oracle's mean over every holding and starter -- 4.769152 at the standard
    size. The oracle takes 16.6 s to say it and the table is built in 30 ms.
    """
    table = shows.table_for(size)
    index = table.indexer()
    counts = np.zeros(table.classes, dtype=np.int64)
    for holding in combinations(deck_of(size), size.kept):
        counts[index(holding)] += 1

    got = float((counts * table.total).sum()) / float((counts * table.starters).sum())
    assert got == pytest.approx(exact.mean_show(size), abs=1e-12)


def test_a_class_value_is_the_exact_show_over_the_deck_minus_the_keep():
    """Exact, not sampled: the table stores integer sums and the count they came from."""
    size = MINI
    table = shows.table_for(size)
    index = table.indexer()
    for holding in list(combinations(deck_of(size), size.kept))[::97]:
        starters = [card for card in deck_of(size) if card not in holding]
        want = sum(rules_show.score(holding, starter, size, False)
                   for starter in starters) / len(starters)
        assert table.at(index(holding)) == pytest.approx(want)


def test_every_class_is_built_through():
    """A class with no starters would mean a hole the enumeration never reached."""
    for size in (MINI, STANDARD):
        table = shows.table_for(size)
        assert (table.starters == size.deck - size.kept).all()


def test_a_partial_table_is_refused_rather_than_averaged():
    size = MINI
    table = shows.table_for(size)
    broken = table.starters.copy()
    broken[3] = 0
    with pytest.raises(ValueError, match='not built through'):
        shows.Shows(size, table.total, broken)


# --- the parallel build (§6.8) --------------------------------------------------------------------

def test_workers_change_nothing_but_the_wall_clock():
    """
    The split is by holding range and a class straddling a boundary is computed twice with the same
    answer, so the merge is a maximum. Identical output is the only acceptable result.
    """
    serial = shows.table_for(MINI)
    parallel = shows.table_for(MINI, workers=4)
    assert np.array_equal(serial.total, parallel.total)
    assert np.array_equal(serial.starters, parallel.starters)


def test_the_two_binomial_tables_are_not_interchangeable():
    """
    The bug this caught: `keeps.tables` ranks *ranks* and reaches `ranks + kept`, while unranking a
    *holding* reaches the whole deck. Passing the first where the second belongs unranks to a
    holding with **repeated cards** -- and the class index accepts that quietly, because four copies
    of one card is a perfectly legal rank multiset. So the chunk would have filled real classes with
    wrong rows. `sweep` checks its start is strictly increasing for that reason, and `-1` here is
    that check firing rather than the class index refusing.

    Started part-way in, because that is where it bites: rank zero unranks to the lowest holding
    whatever the table says, so the serial build was right and only the split one was not.
    """
    size = MINI
    spec, where, tuples, table = keeps.tables(size)
    rules = kernel.rules_of(size)
    counts, ways = kernel.scratch_of(size)
    n = keeps.count(size)
    got = shows.sweep(500, 510, size.kept, size.deck, rules, spec, where, tuples, table,
                      table,                      # deliberately the wrong table
                      keeps.scratch_of(size), counts, ways,
                      np.zeros(size.deck, dtype=np.int64), np.zeros(size.deck, dtype=np.int64),
                      np.zeros(size.kept, dtype=np.int64),
                      np.zeros(n, dtype=shows.STORED), np.zeros(n, dtype=shows.STORED))
    assert got == -1


# --- the artifact (§6.7) --------------------------------------------------------------------------

def test_the_table_round_trips_through_an_artifact(tmp_path):
    path = tmp_path / 'shows.npz'
    first = shows.table_for(MINI, path)
    assert path.exists()
    second = shows.table_for(MINI, path)
    assert np.array_equal(first.total, second.total)
    assert np.array_equal(first.starters, second.starters)


def test_a_table_keyed_to_another_size_is_rebuilt_rather_than_served(tmp_path):
    path = tmp_path / 'shows.npz'
    shows.table_for(MINI, path)
    other = Size(ranks=4, suits=4, dealt=4, kept=2, target=61, jack=None)
    got = shows.table_for(other, path)
    assert got.classes == keeps.count(other) != keeps.count(MINI)
