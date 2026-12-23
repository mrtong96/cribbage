"""
The compiled head pass against the interpreted one (§18.5 V4, §7.4).

`head_kernel.py` restates `head.descend` and `head.respond` over flat arrays and exists only to be
fast, so it has to agree with them. With a fixed strategy the agreement is **exact** — both sides sum
the same terms over the same branches — and that is asserted rather than approximated.

Under regret matching the two legitimately differ. `head.descend` recurses, so a node with two
parents is visited twice and its regret moves between the visits; the kernel walks the DAG, computes
each strategy once and updates every regret at the end. The kernel is right where they differ, so
what is checked there is that it converges, not that it matches.
"""
import numpy as np
import pytest

from version_4.src.pegging import head, head_kernel, serving, tail, window
from version_4.src.rules.pegging import MAX_COUNT

MODELS = 'version_4/resources/models/'


@pytest.fixture(scope='module')
def built():
    weights = head.joint(head.served_keeps())
    nodes, root = head.build(weights)
    values, layout = tail.load()
    blocks = head.leaves(nodes, layout, values)
    table = serving.load(MODELS + 'peg_table.npz')
    frozen = head.trained(nodes, table)
    return nodes, root, blocks, frozen, head_kernel.Flat(nodes, root, blocks)


def test_the_order_is_topological(built):
    """Parents before children, or a value is read before it is written."""
    nodes, root, _, _, flat = built
    place = {int(index): step for step, index in enumerate(flat.order)}
    assert place[root] == 0
    for index, node in enumerate(nodes):
        if index not in place or node.leaf is not None:
            continue
        kids = list(node.kids)
        for extra in (node.pass_to, node.reset_to):
            if extra >= 0:
                kids.append(extra)
        for kid in kids:
            assert place[kid] > place[index], f'{kid} is placed before its parent {index}'


def test_the_value_pass_is_exact(built):
    """The one number that pins the whole tree, computed twice by different code."""
    nodes, root, blocks, frozen, flat = built
    want = head.value(nodes, root, blocks, frozen)
    head_kernel.load(flat, frozen)
    assert head_kernel.run(flat) == pytest.approx(want, abs=1e-9)
    assert want == pytest.approx(-1.1732, abs=5e-5)


@pytest.mark.parametrize('seat', [head.PONE, head.DEALER])
def test_the_best_response_is_exact(built, seat):
    """
    Both seats, because the dealer's is the one with a sign in it: every value is a differential to
    the pone, and a responder maximising the wrong side still produces a plausible number.
    """
    nodes, root, blocks, frozen, flat = built
    ones = (np.ones(nodes[root].shape[0]), np.ones(nodes[root].shape[1]))
    want = float((nodes[root].chance
                  * head.respond(nodes, blocks, root, seat, *ones, frozen)).sum())
    head_kernel.load(flat, frozen)
    assert head_kernel.run(flat, seat=seat) == pytest.approx(want, abs=1e-9)


def test_exploitability_agrees_with_the_interpreted_measure(built):
    nodes, root, blocks, frozen, flat = built
    want = head.exploitability(nodes, root, blocks, frozen)
    got = head_kernel.exploitability(flat, frozen)
    assert got == pytest.approx(want, abs=1e-9)


def test_regret_matching_matches_the_array_version(built):
    """The kernel writes its own; a strategy that drifted would move every number quietly."""
    nodes, _, _, _, flat = built
    rng = np.random.default_rng(3)
    flat.regret[:] = rng.normal(size=flat.regret.shape)
    for index, node in enumerate(nodes):
        if node.leaf is not None:
            continue
        rows, acts = node.legal.shape
        head_kernel._match(flat.regret, flat.legal, flat.sigma, flat.roff[index], rows, acts)
        got = flat.sigma[flat.roff[index]:flat.roff[index + 1]].reshape(rows, acts)
        block = flat.regret[flat.roff[index]:flat.roff[index + 1]].reshape(rows, acts)
        assert got == pytest.approx(head.matching(block, node.legal))
        if index > 400:
            break


def test_single_precision_costs_nothing_that_matters(built):
    """
    Half the bandwidth for an error of about 1e-7, against a quantity nothing reads past 1e-4. The
    memory is the point: `float32` halves what a tree holds, and the head is bandwidth-bound.
    """
    nodes, root, blocks, frozen, _ = built
    want = head.value(nodes, root, blocks, frozen)
    lean = head_kernel.Flat(nodes, root, blocks, dtype=np.float32)
    head_kernel.load(lean, frozen)
    assert head_kernel.run(lean) == pytest.approx(want, abs=1e-5)


def test_solving_lowers_exploitability(built):
    """
    The DAG pass is a different iteration from the recursive one, so it is checked by what it does
    rather than by matching: a short solve has to take a clear share of the frozen gap.
    """
    nodes, root, blocks, frozen, flat = built
    before = sum(head_kernel.exploitability(flat, frozen)[:2])
    average = head_kernel.solve(flat, nodes, iterations=25)
    after = sum(head_kernel.exploitability(flat, average)[:2])
    assert after < before / 2, (before, after)


# --- reach as a mass (§18.6 W6) --------------------------------------------------------------

def test_the_reach_a_pass_forwards_is_not_also_sent_to_the_reset(built):
    """
    Every deal reaches exactly one leaf, so the mass over the leaves is **one**.

    A stuck seat says go and the other seat is asked next, so all of the blocked mass belongs to
    `pass_to`; if that seat is stuck too it is `pass_to` that resets, one hop later and to the same
    node. Sending it to both instead delivered the same mass twice and read **1.062**.

    It survived a long time because it is invisible to everything else. The value pass *selects*
    between the pass and the reset rather than summing them, and both carry the same number there,
    so §18.5's figures were exact throughout. And the duplication is a uniform factor on one node's
    reach, which regret matching normalises away inside an information set -- a 200-iteration solve
    read 0.0199 either way. Only a caller treating reach as a probability could see it, so this is
    the test that has to.
    """
    nodes, root, blocks, frozen, flat = built
    head_kernel.load(flat, frozen)
    head_kernel.run(flat)

    total = 0.0
    for index, node in enumerate(nodes):
        if node.leaf is None:
            continue
        rows, cols = node.shape
        base = int(flat.poff[index])
        pone = flat.reach[base:base + rows]
        dealer = flat.reach[base + rows:base + rows + cols]
        total += float((np.asarray(node.chance) * np.outer(pone, dealer)).sum())
    assert total == pytest.approx(1.0, abs=1e-6), total


@pytest.mark.parametrize('pone, dealer', [
    ((9, 9, 10, 10), (11, 11, 12, 12)),      # every card ten-value, so a go inside four is forced
    ((0, 1, 2, 3), (4, 5, 6, 7)),            # and low cards, where no go can happen
])
def test_one_deals_reach_matches_walking_that_deal(built, pone, dealer):
    """
    The same invariant made local, and by a route that shares nothing with the kernel.

    For a single deal the leaf mass is `reach_pone[u] * reach_dealer[v]` at the holdings that deal
    leaves, so it has to sum to one. Walking the tree by hand for that deal gives the truth. The
    forced-go case is the one that read exactly **2x** on every post-reset leaf; the low-card case
    is the control, and it was correct all along.
    """
    nodes, root, blocks, frozen, flat = built
    head_kernel.load(flat, frozen)
    head_kernel.run(flat)

    def index_of(ranks):
        return head.WHERE[len(ranks)][tuple(sorted(ranks))]

    def walk(at, mine, theirs, chance, seen):
        node = nodes[at]
        if node.leaf is not None:
            seen[at] = seen.get(at, 0.0) + chance
            return
        hands = (mine, theirs)
        acting = hands[node.turn]
        row = index_of(acting)
        live = [(slot, rank) for slot, rank in enumerate(node.acts)
                if rank in acting and node.count + window.PIPS[rank] <= MAX_COUNT]
        if live:
            for slot, rank in live:
                share = float(flat.sigma[int(flat.roff[at]) + row * len(node.acts) + slot])
                if share <= 0.0:
                    continue
                rest = list(acting)
                rest.remove(rank)
                after = ((tuple(rest), theirs) if node.turn == 0 else (mine, tuple(rest)))
                walk(node.kids[slot], after[0], after[1], chance * share, seen)
            return
        other = hands[1 - node.turn]
        onwards = node.pass_to if any(
            rank in other and node.count + window.PIPS[rank] <= MAX_COUNT
            for rank in set(other)) else node.reset_to
        walk(onwards, mine, theirs, chance, seen)

    exact: dict = {}
    walk(root, pone, dealer, 1.0, exact)
    assert sum(exact.values()) == pytest.approx(1.0, abs=1e-9), 'the hand-walk itself is wrong'

    got = 0.0
    for at, _chance in exact.items():
        node = nodes[at]
        left = []
        for seat, whole in ((0, pone), (1, dealer)):
            rest = list(whole)
            for rank in node.laid[seat]:
                rest.remove(rank)
            left.append(tuple(rest))
        base = int(flat.poff[at])
        got += (float(flat.reach[base + index_of(left[0])])
                * float(flat.reach[base + node.shape[0] + index_of(left[1])]))
    assert got == pytest.approx(1.0, abs=1e-9), got
