"""
The head solver against games small enough to know the answer to.

§7.4's rule, applied to a solver rather than a rule transcription: a convergence curve that goes down
is not evidence the fixed point is the right one. So the tests here hand `Head` a synthetic value
table whose equilibrium can be written out by hand, and check the solver finds it.

`Head` needs only the joint, a value table and the layout maps, and none of them have to come from
cribbage. That is what makes a two-keep, two-rank game constructible here, and it is the same trick
Sec 10.3 used on the endgame solver.
"""
import numpy as np
import pytest

from prototype.pegging_head import head as head_mod
from prototype.pegging_head import tail

NUM_RANKS = head_mod.NUM_RANKS


def synthetic(payoffs: np.ndarray, weights: np.ndarray) -> head_mod.Head:
    """
    A `Head` over `k` keeps and two ranks whose payoff blocks are exactly `payoffs`.

    `payoffs[lead, response]` is the `(pone keep, dealer keep)` block that `Head.pair` must hand
    back. `pair` subtracts the real lay points, so they are added back into the value table -- the
    scoring rules are tested in `test_tail.py` and are not what is under test here.

    Every keep here holds both ranks and leaves a distinct remainder, so the hand space and the keep
    space coincide and `slot` is the identity. That is the same bijection `layout` relies on, held
    at a size small enough to write the equilibrium out by hand.
    """
    keeps = weights.shape[0]
    mask = np.zeros((keeps, NUM_RANKS), dtype=bool)
    mask[:, :2] = True
    remainder = np.tile(np.arange(keeps, dtype=np.int32)[:, None], (1, NUM_RANKS))
    slot = np.tile(np.arange(keeps, dtype=np.int32)[None, :], (NUM_RANKS, 1))

    values = np.zeros((NUM_RANKS, NUM_RANKS, keeps, keeps), dtype=np.float32)
    for lead in range(2):
        for response in range(2):
            values[lead, response] = payoffs[lead, response] + tail.lay_points((lead,), response)
    return head_mod.Head(values, weights, mask, remainder, slot)


def solve(engine, iterations=4_000):
    for _ in range(iterations):
        head_mod.iterate(engine)
    return head_mod.averaged(engine)


def test_the_payoff_block_is_what_was_asked_for():
    """Everything below rests on `synthetic` round-tripping, so check that first."""
    want = np.arange(2 * 2 * 2 * 2, dtype=float).reshape(2, 2, 2, 2) - 5.0
    weights = np.full((2, 2), 0.25)
    engine = synthetic(want, weights)
    for lead in range(2):
        for response in range(2):
            chance, payoff = engine.pair(lead, response)
            assert payoff == pytest.approx(want[lead, response])
            assert chance == pytest.approx(weights)


def test_a_perfect_information_head_reaches_the_minimax_value():
    """
    One holding a side: the dealer sees the lead and knows everything, so the game is a two-move
    tree with a pure value, `max over leads of min over responses`. No mixing is needed and none
    should survive averaging.
    """
    table = np.array([[3.0, -1.0], [0.0, 2.0]])
    payoffs = table.reshape(2, 2, 1, 1)
    engine = synthetic(payoffs, np.ones((1, 1)))
    lead, answer = solve(engine)

    want = max(min(table[first]) for first in range(2))
    assert want == pytest.approx(0.0)                      # lead the second, answered by the first

    gap = head_mod.exploitability(engine, lead, answer)
    assert sum(gap) == pytest.approx(0.0, abs=2e-3)
    assert lead[0, 1] > 0.99, 'the dominated lead should be abandoned'
    assert answer[0, 1, 0] > 0.99, 'the dealer should punish it'


def test_a_signalling_head_makes_the_solver_mix():
    """
    Two holdings that share both ranks, wanting opposite things. The dealer cannot tell them apart
    -- it sees the lead, not the keep -- so a pure lead from either would be read and punished, and
    the fixed point has to mix. A solver that only ever hardened onto one action would pass the test
    above and fail this one.
    """
    payoffs = np.zeros((2, 2, 2, 2))
    payoffs[0, 0] = [[2.0, 2.0], [-2.0, -2.0]]             # keep 0 wants the first lead answered so
    payoffs[0, 1] = [[-2.0, -2.0], [2.0, 2.0]]             # keep 1 wants the other answer
    payoffs[1, 0] = [[-2.0, -2.0], [2.0, 2.0]]
    payoffs[1, 1] = [[2.0, 2.0], [-2.0, -2.0]]
    engine = synthetic(payoffs, np.full((2, 2), 0.25))
    lead, answer = solve(engine)

    gap = head_mod.exploitability(engine, lead, answer)
    assert sum(gap) == pytest.approx(0.0, abs=5e-3)
    for k in range(2):
        assert 0.2 < lead[k, 0] < 0.8, f'keep {k} went pure at {lead[k, 0]:.2f}'
    for first in range(2):
        assert 0.2 < answer[0, first, 0] < 0.8


def test_exploitability_is_never_negative():
    """
    A best response is a maximum over the actions actually played, so it can only be at least as
    good. §8.4 recorded a version of this measure that went negative, which meant the reach weights
    were wrong -- so it is asserted rather than assumed.
    """
    rng = np.random.default_rng(11)
    for _ in range(20):
        payoffs = rng.normal(size=(2, 2, 3, 3))
        weights = rng.random((3, 3))
        engine = synthetic(payoffs, weights / weights.sum())
        lead, answer = head_mod.averaged(engine)           # uniform, nothing accumulated yet
        gain_pone, gain_dealer = head_mod.exploitability(engine, lead, answer)
        assert gain_pone >= -1e-9 and gain_dealer >= -1e-9


def test_the_gap_falls_and_keeps_falling():
    """
    Regret matching bounds the average strategy's gap by order one over the square root of the
    iteration count. That is a bound on the trend and not a promise about any single step -- the
    curve does tick up now and then, which is why this checks halving over a window rather than
    step-by-step descent. A fixed threshold would only be asserting the payoff scale of whatever
    random game the seed happened to draw.
    """
    rng = np.random.default_rng(5)
    payoffs = rng.normal(size=(2, 2, 3, 3))
    weights = rng.random((3, 3))
    engine = synthetic(payoffs, weights / weights.sum())

    seen = []
    for step in range(8_000):
        head_mod.iterate(engine)
        if (step + 1) % 500 == 0:
            lead, answer = head_mod.averaged(engine)
            seen.append(sum(head_mod.exploitability(engine, lead, answer)))
    half = len(seen) // 2
    assert seen[-1] < seen[0] / 2, seen
    assert np.mean(seen[half:]) < np.mean(seen[:half]) / 1.5, seen


def test_the_value_agrees_between_the_two_ways_of_summing_it():
    """
    `iterate` returns the value as a by-product of the regret pass; `gap.value` sums it directly.
    They are different arithmetic over the same quantity, so they must agree -- which is what pins
    down that the joint is counted exactly once.
    """
    from prototype.pegging_head import gap

    rng = np.random.default_rng(3)
    payoffs = rng.normal(size=(2, 2, 4, 4))
    weights = rng.random((4, 4))
    engine = synthetic(payoffs, weights / weights.sum())

    for _ in range(50):
        head_mod.iterate(engine)
    lead, answer = engine.strategies()
    direct = gap.value(engine, lead, answer)
    assert head_mod.iterate(engine) == pytest.approx(direct)


def test_the_remainder_map_drops_exactly_the_card_led():
    """`layout` is the join between the keep list and the tail table; an off-by-one here is silent."""
    from prototype.endgame import priors
    from prototype.pegging_head import table

    hands, _ = table.three_card_hands()
    mask, remainder, slot = head_mod.layout()
    keeps = priors.keep_ranks()
    for k in (0, 17, 500, 1_200, len(keeps) - 1):
        keep = tuple(keeps[k])
        assert set(np.flatnonzero(mask[k])) == set(keep)
        for rank in set(keep):
            assert hands[remainder[k, rank]] == tuple(sorted(tail.drop(keep, rank)))
            assert slot[rank, remainder[k, rank]] == k


def test_every_lead_partitions_the_keeps_evenly():
    """
    The bijection `layout` documents, asserted rather than argued: for each rank exactly 455 of the
    1,820 keeps can lead it, and they land on the 455 rows of the tail table one for one. The whole
    455-space rewrite of the solve is wrong if this is off by even one.
    """
    from prototype.pegging_head import table

    hands, _ = table.three_card_hands()
    mask, remainder, slot = head_mod.layout()
    for rank in range(NUM_RANKS):
        holders = np.flatnonzero(mask[:, rank])
        assert len(holders) == len(hands)
        assert sorted(remainder[holders, rank]) == list(range(len(hands)))
        assert (remainder[slot[rank], rank] == np.arange(len(hands))).all()
