"""
The ladder's scheduling, which is the only thing about `tools/rate.py` a test can hold (§4.6).

What is pinned is that cutting an edge into chunks is a **scheduling** decision and nothing else.
`pairs.observe` plays its `at`-th pair at `seed + at`, so cutting at pair offsets hands the same
seeds to the same matchups in the same order, and the scores concatenate back bit for bit. A cut
that changed the games would make every rating in §4.6 incomparable with the ones already
recorded, and it would do it silently.

The defect this guards against was measured rather than imagined: one task a worker leaves nothing
for a worker that finishes early to take, and because edge costs differ by orders of magnitude --
`uniform` answers instantly where two mounted models take hours -- three of six workers sat at
zero CPU for a two-hour phase. `tools/duel.py` already had the shape this wants and is tested for
it; this is the same invariant in the tool that lacked it.
"""
from version_6.tools import rate


def test_the_chunks_of_an_edge_tile_its_seed_range_exactly():
    """
    Every pair the uncut run would have played, once, in order, and nothing else.

    This is the whole correctness argument for the cut: `observe` is a function of its seed range,
    so a tiling of that range is the same observation however it is scheduled.
    """
    edges = [('a', 'b'), ('b', 'c'), ('a', 'c')]
    for each in (4_000, 1_000, 300, 7):
        got = rate._chunked(edges, each, 5)
        for at, pair in enumerate(edges):
            seeds = [one for first, second, seed, many in got if (first, second) == pair
                     for one in range(seed, seed + many)]
            assert seeds == list(range(5 + at * each, 5 + (at + 1) * each))
        assert sum(many for *_, many in got) == each * len(edges)
        #: and no deck is dealt to two edges, which is what `rate.fit` assumes and what an
        #: offset of one silently broke
        every = [one for _, _, seed, many in got for one in range(seed, seed + many)]
        assert len(set(every)) == len(every)


def test_a_cut_edge_is_the_uncut_one_bit_for_bit():
    """The claim above against the real `observe`, rather than against its seed arithmetic."""
    from version_6.src.bot.simple import Greedy, Uniform
    from version_6.src.ladder import pairs
    from version_6.src.rules.size import CRAMPED as S

    whole = pairs.observe(Uniform(S), Greedy(S), S, pairs=60, seed=11)
    cut = ()
    for lo, hi in rate._split(60, 5):
        cut += pairs.observe(Uniform(S), Greedy(S), S, pairs=hi - lo, seed=11 + lo).scores
    assert cut == whole.scores


def test_there_are_more_tasks_than_workers_to_steal_from():
    """
    The defect itself, stated as the property that would have caught it.

    Six edges on six workers gave six tasks, so the makespan was the slowest single edge however
    the pool dispatched them. The fix is not a better assignment, it is having anything left to
    assign.
    """
    edges = [('a', 'b'), ('b', 'c'), ('a', 'c'), ('a', 'd'), ('b', 'd'), ('c', 'd')]
    got = rate._chunked(edges, 4_000, 0)
    assert len(got) >= rate.SPARE * len(edges)
    #: and the cut does not depend on how many workers will run it
    assert rate._chunked(edges, 4_000, 0) == got


def test_a_short_run_is_not_cut_into_slivers():
    """`FLOOR` holds, because a chunk that costs a mount to save a second is a loss (§4.6)."""
    edges = [('a', 'b')]
    assert len(rate._chunked(edges, rate.FLOOR - 1, 0)) == 1
    assert len(rate._chunked(edges, 10 * rate.FLOOR, 0)) == rate.CHUNKS


def test_the_chunks_rejoin_into_one_observation_an_edge():
    """
    What the fit and the matchup table see is unchanged by the cut.

    The scores must come back in the order they were played, because an `Observation` is the
    record of a run and not a bag of results -- `--into` writes it and §4.6 reads it back.
    """
    done = [[('a', 'b', 0, (1.0, 0.5)), ('a', 'b', 2, (0.0,))],
            [('a', 'b', 3, (1.0,)), ('a', 'c', 7, (0.5, 0.5))]]
    got = rate._gathered(done)
    assert [(one.first, one.second) for one in got] == [('a', 'b'), ('a', 'c')]
    assert got[0].scores == (1.0, 0.5, 0.0, 1.0)
    assert got[0].seed == 0 and got[0].pairs == 4
    assert got[1].scores == (0.5, 0.5)


def test_the_blocks_tile_the_chunks_whatever_the_worker_count():
    """
    The dispatch itself: no chunk dropped, none run twice, order preserved.

    This is the line that actually changed in `main`, and it is the one that would lose pairs
    silently -- a short ladder reads as a fast one rather than as a broken one.
    """
    edges = [('a', 'b'), ('b', 'c'), ('a', 'c'), ('a', 'd')]
    numbered = rate._chunked(edges, 4_000, 0)
    for count in (1, 2, 3, 6, 10, 64):
        blocks = min(rate.SPARE * count, len(numbered))
        jobs = [one for one in (numbered[lo:hi] for lo, hi in
                                rate._split(len(numbered), blocks)) if one]
        assert [one for job in jobs for one in job] == numbered
        assert sum(len(job) for job in jobs) == len(numbered)
