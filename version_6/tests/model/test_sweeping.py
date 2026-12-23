"""
A policy sweep split across processes (M14, DESIGN.md §4.3k, §6.5).

The sweep is what a round costs -- three and a quarter hours of a round's three and a quarter at
`STANDARD` -- so this exists for the wall clock and must therefore be invisible in the answer.
That is the whole of what is asserted here: **a split sweep is the serial sweep**, tally for
tally and representative for representative, and a split round is the serial round.

The one thing that could make it not so is the class representative, which is the only field of
`Counts` that is not a number. Two shards that both met a class disagree about which member to
hold, any member is as good as any other for scoring, and so a wrong rule here would be invisible
in every table and visible only in `starter_rows`'s identity. It is pinned twice below.
"""
import itertools
import pickle

import numpy as np
import pytest

from version_6.src.model import alternate, discard, sweeping
from version_6.src.rules.cards import deck_of
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import CRAMPED, MINI

WORKERS = 2


def sampled(size, many, seed=5):
    """A fixed sample of deals, in a fixed order, since a shard is a slice of that order."""
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(seed)
    at = rng.choice(len(every), min(many, len(every)), replace=False)
    return [every[int(i)] for i in at]


@pytest.fixture(scope='module')
def deals():
    return sampled(CRAMPED, 400)


def same(one: discard.Counts, two: discard.Counts) -> None:
    """Every tally of two `Counts`, to the last bit rather than to a tolerance."""
    assert np.array_equal(one.cond, two.cond)
    assert np.array_equal(one.tossed, two.tossed)
    assert np.array_equal(one.pair, two.pair)
    assert np.array_equal(one.kept, two.kept)
    assert (one.from_six != two.from_six).nnz == 0
    assert one.reps == two.reps, 'and the representatives, which is the field that could drift'


@pytest.fixture
def tiny(monkeypatch):
    """`SHARD` down to where a suite-sized sweep still splits, since the floor is in deals."""
    monkeypatch.setattr(sweeping, 'SHARD', 30)


def test_a_split_sweep_is_the_serial_sweep(deals, tiny):
    """
    **The claim the sharding rests on**, and it is exact because every tally is a count.

    Nothing about a deal depends on the deals before it, so splitting the pass can only change
    the answer through the merge -- which is why the merge is addition and why this compares
    rather than trusts it.
    """
    keeper = sweeping.Keeper(CRAMPED, PONE)
    serial = sweeping.swept(CRAMPED, keeper, deals, workers=1)
    split = sweeping.swept(CRAMPED, keeper, deals, workers=WORKERS)
    same(serial, split)
    assert serial.cond.sum() == len(deals), 'and every deal was swept exactly once'


def test_a_split_round_is_the_serial_round(deals, tiny):
    """
    The same claim one level up, where the policy being swept is priced and has to cross.

    A `Keeper` carries what `discard.choose` reads -- the pair matrix, the axes, the opponent's
    tables -- and a worker rebuilds the policy from them. If any of that failed to travel the
    sweep would still return counts, of a different policy, so the round is compared and not the
    pickling.
    """
    few = deals[:120]
    window = alternate.window_of(CRAMPED, 5)
    serial = alternate.alternate(CRAMPED, rounds=1, steps=10, hands=few, window=window, workers=1)
    split = alternate.alternate(CRAMPED, rounds=1, steps=10, hands=few, window=window,
                                workers=WORKERS)
    assert serial[-1].value == split[-1].value, 'the solve is untouched by any of this'
    for seat in (PONE, DEALER):
        same(serial[-1].fresh[seat], split[-1].fresh[seat])
        assert np.array_equal(serial[-1].tables[seat].keeps, split[-1].tables[seat].keeps)


def test_the_shards_of_a_sweep_partition_the_deals_in_order(deals):
    """
    `_cuts` is where a deal could be swept twice or not at all, and either is silent.

    Counts would still be counts and tables would still normalise; the sweep would just be of a
    sample nobody chose. In order because the merge keeps the earlier representative.
    """
    for parts in (1, 2, 3, 7, 13):
        cuts = sweeping._cuts(len(deals), parts)
        assert cuts[0] == 0 and cuts[-1] == len(deals)
        assert cuts == sorted(cuts)
        rebuilt = []
        for at in range(parts):
            rebuilt.extend(deals[cuts[at]:cuts[at + 1]])
        assert rebuilt == list(deals), 'every deal once, and in the order it arrived'


def test_two_sweeps_of_different_deals_add_to_the_sweep_of_both(deals):
    """Addition is what a shard is, so it is checked against the pass it stands in for."""
    room = discard.counting_room(CRAMPED)
    keeper = sweeping.Keeper(CRAMPED, PONE)
    whole = discard.sweep_counts(CRAMPED, keeper, room, deals)
    head = discard.sweep_counts(CRAMPED, keeper, room, deals[:150])
    tail = discard.sweep_counts(CRAMPED, keeper, room, deals[150:])
    same(whole, head + tail)


def test_adding_two_decks_is_refused(deals):
    """The one way two `Counts` can be meaningless together, and it is a shape error at best."""
    one = discard.sweep_counts(CRAMPED, sweeping.Keeper(CRAMPED, PONE),
                               discard.counting_room(CRAMPED), deals[:20])
    two = discard.sweep_counts(MINI, sweeping.Keeper(MINI, PONE),
                               discard.counting_room(MINI), sampled(MINI, 20))
    with pytest.raises(ValueError, match='not the same deck'):
        one + two


def test_the_earlier_shard_keeps_the_representative(deals):
    """
    Which member of a class is held changes nothing a table says and everything an identity says.

    So the rule is fixed rather than incidental: the earlier shard wins, and a sweep of the deals
    in one order holds exactly what a split of that same order holds.
    """
    room = discard.counting_room(CRAMPED)
    keeper = sweeping.Keeper(CRAMPED, PONE)
    head = discard.sweep_counts(CRAMPED, keeper, room, deals[:150])
    tail = discard.sweep_counts(CRAMPED, keeper, room, deals[150:])
    merged = head + tail
    shared = [at for at, rep in enumerate(head.reps) if rep is not None and tail.reps[at]]
    assert shared, 'the two shards really do both reach some classes'
    assert any(head.reps[at] != tail.reps[at] for at in shared), 'and disagree about one'
    for at in shared:
        assert merged.reps[at] == head.reps[at]


def test_a_keeper_rebuilds_itself_on_the_other_side(deals):
    """
    What crosses is what the policy *is*, and the built policy is not part of it.

    A closure cannot be pickled, and a `Keeper` that sent its built `_pick` would be sending a
    closure over a worker's scratch -- the one thing that must not be shared between processes.
    """
    keeper = sweeping.Keeper(CRAMPED, PONE)
    keeper(deals[0])
    assert keeper.__getstate__().get('_pick', 'absent') == 'absent'
    again = pickle.loads(pickle.dumps(keeper))
    assert again._pick is None, 'the other side builds its own, over its own room'
    assert [again(hand) for hand in deals[:40]] == [keeper(hand) for hand in deals[:40]]


def test_an_exhaustive_sweep_runs_here(refuse_a_pool):
    """
    `None` is every deal, which is a reduced-size affair and not worth a pool.

    It is also the shape a generator would arrive in, which is why the enumeration stays inside
    `sweep_counts` rather than being materialised to be sliced.
    """
    keeper = sweeping.Keeper(MINI, PONE)
    got = sweeping.swept(MINI, keeper, None, workers=WORKERS)
    want = discard.sweep_counts(MINI, keeper, discard.counting_room(MINI), None)
    same(got, want)


@pytest.fixture
def refuse_a_pool(monkeypatch):
    """A pool that cannot be started, so "it ran here" is asserted and not inferred from a time."""
    def refuse(*args, **kwargs):
        raise AssertionError('this sweep should not have started a pool')
    monkeypatch.setattr(sweeping.mp, 'Pool', refuse)


def test_a_sweep_too_small_to_pay_for_a_pool_runs_here(deals, refuse_a_pool):
    """
    A worker is spawned, so it pays for its own imports before it sweeps a single deal.

    The floor is in deals a worker rather than in seconds because the caller that would trip it
    is a test or a reduced size, where the whole sweep is shorter than one worker's startup --
    and `workers=None` means *the machine*, so this cannot be left to callers to remember.
    """
    got = sweeping.swept(CRAMPED, sweeping.Keeper(CRAMPED, PONE), deals, workers=None)
    want = discard.sweep_counts(CRAMPED, sweeping.Keeper(CRAMPED, PONE),
                                discard.counting_room(CRAMPED), deals)
    assert len(deals) < sweeping.SHARD * 2, 'this sample is below the floor, which is the point'
    same(got, want)


def test_workers_are_dropped_rather_than_the_split_refused(deals, monkeypatch):
    """Above the floor by three shards and not fourteen, the answer is three workers, not one."""
    monkeypatch.setattr(sweeping, 'SHARD', 100)
    seen = []

    class Counted:
        def __init__(self, count, **kwargs):
            seen.append(count)
            raise RuntimeError('counted')
    monkeypatch.setattr(sweeping.mp, 'Pool', Counted)
    with pytest.warns(RuntimeWarning, match='rather than 14'):
        with pytest.raises(RuntimeError, match='counted'):
            sweeping.swept(CRAMPED, sweeping.Keeper(CRAMPED, PONE), deals[:350], workers=14)
    assert seen == [3], '350 deals at 100 a shard is three workers whatever the machine has'


def test_a_caller_that_asked_for_the_machine_is_not_warned_at(deals, recwarn):
    """
    `None` is not a request for fourteen, so dropping to one is not a degraded run.

    §6.5 warns where a caller got fewer processes than it asked for, and the suite would be full
    of warnings about reduced-size sweeps that were never going to want a pool.
    """
    sweeping.swept(CRAMPED, sweeping.Keeper(CRAMPED, PONE), deals, workers=None)
    assert [got for got in recwarn if issubclass(got.category, RuntimeWarning)] == []
