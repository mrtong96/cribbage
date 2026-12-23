"""
The 4-ply head solve (§18.5 V3).

Two kinds of check, because the solver has two kinds of failure.

**The tree can disagree with the enumeration.** `head.build` walks the play a fourth time, so every
leaf it reaches must have a row in the table `window.walk` laid out. That is asserted directly rather
than inferred — a leaf without a row reads as zero and says nothing about it.

**The solve can be wrong in a way that still converges.** Regret matching produces a falling curve
whether or not the regrets mean anything — the prototype this replaces ran a full solve with the
dealer's regret sign inverted and the curve looked reasonable while the iterate ran away from the
game's value. So the solver is put on games whose equilibrium can be written out by hand, and the
one number that pins the whole tree at once is checked: with the served strategy in place, the root
value must be what the served model itself scores.
"""
import numpy as np
import pytest

from version_4.src.pegging import head, serving, tail, window
from version_4.src.pegging.key import HELD

MODELS = 'version_4/resources/models/'


@pytest.fixture(scope='module')
def solved():
    """The real tree, its leaves and the frozen strategy over it."""
    weights = head.joint(head.served_keeps())
    nodes, root = head.build(weights)
    values, layout = tail.load()
    blocks = head.leaves(nodes, layout, values)
    table = serving.load(MODELS + 'peg_table.npz')
    return nodes, root, blocks, head.trained(nodes, table)


# --------------------------------------------------------------------------- the tree

def test_every_leaf_the_tree_reaches_has_a_row(solved):
    """
    The containment that matters: a leaf without a row is read as zero, silently.

    Not equality, and the asymmetry is worth naming. `window.walk` **settles** outstanding gos
    before returning, so it yields both the unsettled position four cards leave and the settled
    continuation of it. `head.build` stops at four cards without settling, because `tail.expected`
    resolves the go itself from wherever it is handed. The table is therefore a superset: it carries
    rows the head reaches *through* a leaf rather than *as* one.
    """
    nodes, _, _, _ = solved
    mine = {node.value_key() for node in nodes if node.leaf is not None}
    theirs = {route.value.key() for route in window.walk(4)}
    assert mine - theirs == set(), 'the tree reaches positions the enumeration does not'
    assert mine, 'no leaves at all'


def test_the_only_leaf_without_a_row_is_the_unreachable_one(solved):
    """
    One depth-four position has nothing reachable behind it and `tail.plan` drops it. Getting there
    needs a double go closing the series after three cards, and a seat holding an ace can never be
    stuck — that takes a count above thirty, and thirty-one is not reachable with three cards.
    """
    nodes, _, _, _ = solved
    _, layout = tail.load()
    have = {value.key() for value in layout.values}
    missing = {node.value_key() for node in nodes
               if node.leaf is not None and node.value_key() not in have}
    assert missing == {((0,), 1, 0, 1, 0, (2, 2))}, missing


def test_the_holder_map_is_a_bijection_at_every_ply():
    """
    Every gather and scatter in the solve is this map, so an off-by-one here is wrong everywhere and
    visible nowhere. An `n`-card multiset containing `r` is an `(n-1)`-card multiset with `r` added.
    """
    for n in (1, 2, 3, 4):
        step = head.HOLDERS[n]
        for rank in range(len(head.PLAIN[0]) + 13 - 1):
            if rank >= 13:
                break
            parents = step[rank]
            assert len(set(parents.tolist())) == len(parents), 'not injective'
            for child, parent in enumerate(parents):
                whole = head.PLAIN[n][parent]
                assert tuple(sorted(head.PLAIN[n - 1][child] + (rank,))) == whole


def test_the_chance_block_sums_to_the_deal(solved):
    """
    The root chance is the deal itself, so it is a distribution and every node inherits from it.

    Summed in double precision on purpose. The block is `float32` — 516 million cells across the
    tree, and the largest thing a solve holds — so a `float32` accumulator over 3.3 million entries
    reads 0.9999995 while the stored values sum to 0.9999999999. What is being checked is that the
    distribution is one, not that numpy's accumulator is exact.
    """
    nodes, root, _, _ = solved
    assert nodes[root].chance.sum(dtype=np.float64) == pytest.approx(1.0, abs=1e-9)
    assert (nodes[root].chance >= 0).all()


# --------------------------------------------------------------------------- the solve

def test_the_frozen_strategy_scores_what_the_served_model_scores(solved):
    """
    The one number that exercises the whole tree at once: the go masks, the chance gathers, the
    holder bijections and the leaf reads out of a 1.96 GB table. Nothing else in this module shares
    a code path with the figure it is being compared against.
    """
    nodes, root, blocks, frozen = solved
    assert head.value(nodes, root, blocks, frozen) == pytest.approx(-1.1732, abs=5e-5)


def test_exploitability_is_never_negative(solved):
    """
    A best response is a maximum over the cards actually played, so it can only be at least as good.
    A negative here means the reach weights are wrong, which is how it presented the first time.
    """
    nodes, root, blocks, frozen = solved
    gain_pone, gain_dealer, _ = head.exploitability(nodes, root, blocks, frozen)
    assert gain_pone >= 0.0
    assert gain_dealer >= 0.0


def test_solving_lowers_exploitability(solved):
    """
    The whole point, at a budget small enough to run in a test. The frozen model gives up 0.359 in
    this window; a short solve has to take a clear share of it.
    """
    nodes, root, blocks, frozen = solved
    before = sum(head.exploitability(nodes, root, blocks, frozen)[:2])
    average = head.solve(nodes, root, blocks, iterations=25)
    after = sum(head.exploitability(nodes, root, blocks, average)[:2])
    assert after < before / 2, (before, after)


# --------------------------------------------------------------------------- synthetic games

def synthetic(payoffs: np.ndarray, weights: np.ndarray):
    """
    A tree over `k` keeps and two cards whose payoff blocks are exactly `payoffs`.

    `descend` needs only a chance block, an action mask and the holder maps, and none of them have
    to come from cribbage. Every keep here holds both cards and leaves a distinct remainder, so the
    holder map is the identity — the same bijection at a size where the answer can be written down.
    """
    keeps = weights.shape[0]
    nodes = []
    root = head.Node((), 0, head.PONE, -1, 0, ((), ()))
    root.shape = (keeps, keeps)
    root.chance = weights
    root.can_act = np.ones(keeps, dtype=bool)
    root.can_other = np.ones(keeps, dtype=bool)
    root.legal = np.ones((keeps, 2), dtype=bool)
    root.acts = [0, 1]
    root.points = [0, 0]
    nodes.append(root)

    for first in (0, 1):
        answer = head.Node((first,), 1, head.DEALER, head.PONE, 0, ((first,), ()))
        answer.shape = (keeps, keeps)
        answer.chance = weights
        answer.can_act = np.ones(keeps, dtype=bool)
        answer.can_other = np.ones(keeps, dtype=bool)
        answer.legal = np.ones((keeps, 2), dtype=bool)
        answer.acts = [0, 1]
        answer.points = [0, 0]
        root.kids.append(len(nodes))
        nodes.append(answer)

    blocks = {}
    for first in (0, 1):
        answer = nodes[root.kids[first]]
        for second in (0, 1):
            leaf = head.Node((first, second), 2, head.PONE, head.DEALER, 0,
                             ((first,), (second,)))
            leaf.shape = (keeps, keeps)
            leaf.chance = weights
            leaf.leaf = len(blocks)
            blocks[leaf.leaf] = payoffs[first, second]
            answer.kids.append(len(nodes))
            nodes.append(leaf)

    identity = np.tile(np.arange(keeps, dtype=np.int32)[None, :], (13, 1))
    head.HOLDERS[HELD] = identity
    return nodes, 0, blocks


@pytest.fixture
def restore_holders():
    saved = dict(head.HOLDERS)
    yield
    head.HOLDERS.clear()
    head.HOLDERS.update(saved)


def test_a_perfect_information_head_reaches_the_minimax_value(restore_holders):
    """
    One holding a side: the dealer sees the lead and knows everything, so the game is a two-move
    tree with a pure value, `max over leads of min over answers`. No mixing is needed and none
    should survive averaging.
    """
    table = np.array([[3.0, -1.0], [0.0, 2.0]])
    nodes, root, blocks = synthetic(table.reshape(2, 2, 1, 1), np.ones((1, 1)))
    average = head.solve(nodes, root, blocks, iterations=3_000)
    gain_pone, gain_dealer, live = head.exploitability(nodes, root, blocks, average)

    assert max(min(table[first]) for first in range(2)) == pytest.approx(0.0)
    assert gain_pone + gain_dealer == pytest.approx(0.0, abs=5e-3)
    assert live == pytest.approx(0.0, abs=5e-3)


def test_a_signalling_head_makes_the_solver_mix(restore_holders):
    """
    Two holdings sharing both cards and wanting opposite things. The dealer cannot tell them apart,
    so a pure lead from either would be read and punished and the fixed point has to mix. A solver
    that only ever hardened onto one card passes the test above and fails this one.
    """
    payoffs = np.zeros((2, 2, 2, 2))
    payoffs[0, 0] = [[2.0, 2.0], [-2.0, -2.0]]
    payoffs[0, 1] = [[-2.0, -2.0], [2.0, 2.0]]
    payoffs[1, 0] = [[-2.0, -2.0], [2.0, 2.0]]
    payoffs[1, 1] = [[2.0, 2.0], [-2.0, -2.0]]
    nodes, root, blocks = synthetic(payoffs, np.full((2, 2), 0.25))
    average = head.solve(nodes, root, blocks, iterations=3_000)

    gain_pone, gain_dealer, _ = head.exploitability(nodes, root, blocks, average)
    assert gain_pone + gain_dealer == pytest.approx(0.0, abs=1e-2)
    for keep in range(2):
        assert 0.2 < average[0][keep, 0] < 0.8, f'keep {keep} went pure'


def test_the_dealer_maximises_its_own_side(restore_holders):
    """
    Every value in the tree is a differential to the *pone*, so the dealer's regret is the negation.
    Fed the un-negated gap the dealer plays to lose — and the convergence curve still falls, which
    is why this is asserted on the value rather than on the curve.

    Here the dealer answers a fixed lead and one of its two cards is worth two points less to the
    pone. A dealer maximising its own side takes that one, so the value must fall to it.
    """
    payoffs = np.zeros((2, 2, 1, 1))
    payoffs[0, 0] = 1.0
    payoffs[0, 1] = -1.0
    payoffs[1, 0] = 1.0
    payoffs[1, 1] = -1.0
    nodes, root, blocks = synthetic(payoffs, np.ones((1, 1)))
    average = head.solve(nodes, root, blocks, iterations=800)
    assert head.value(nodes, root, blocks, average) == pytest.approx(-1.0, abs=1e-2)
