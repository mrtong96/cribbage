"""
The compiled tail passes against the interpreted ones.

`tailjit` re-implements `head4.descend` and `head4.respond` over flat arrays, which is the third time
this prototype has written the same recursion down. Sec 7.4 allows that only where something checks
it, and this is the check: the same subgames, the same strategies, the same numbers.

The value pass must agree *exactly*, since both sides sum the same terms in the same order. The best
response must agree too, and that one is worth stating separately: `head4.respond` recurses, so a
node the DAG merged is re-chosen once per route, while the kernel chooses once on the summed reach.
Those could differ in principle -- the kernel is right, because an information set the responder
cannot tell apart must get one answer -- so the test covers subgames with shared nodes, and records
that in practice they land on the same choice.
"""
import numpy as np
import pytest

from prototype.pegging_head import head4, tailjit


@pytest.fixture(scope='module')
def sampled():
    """A spread of tail subgames, drawn where the frozen head actually leaves the hand."""
    nodes, root, blocks = head4.setup(verbose=False)
    frozen = head4.trained(nodes, verbose=False)
    reach = head4.arrivals(nodes, root, blocks, frozen)
    index = np.array(sorted(reach))
    mass = np.array([reach[i].sum() for i in index])
    rng = np.random.default_rng(5)
    out = []
    for spot in rng.choice(len(index), size=4, replace=True, p=mass / mass.sum()):
        node = nodes[int(index[spot])]
        arrive = reach[int(index[spot])]
        start = (node.series, node.count, node.turn, node.last, node.said_go, node.laid)
        sub, sroot, sblocks = head4.build_tail(start, arrive)
        out.append((sub, sroot, sblocks, arrive, head4.trained(sub, verbose=False)))
    return out


def _shared(sub):
    parents = np.zeros(len(sub), int)
    for node in sub:
        for kid in list(node.kids) + [node.pass_to, node.reset_to]:
            if kid >= 0:
                parents[kid] += 1
    return int((parents > 1).sum())


def test_the_kernel_values_a_subgame_the_way_the_recursion_does(sampled):
    for sub, sroot, sblocks, arrive, soft in sampled:
        ones = (np.ones(arrive.shape[0]), np.ones(arrive.shape[1]))
        want = float((arrive * head4.descend(sub, sblocks, sroot, *ones, None, None, soft)).sum())
        flat = tailjit.Flat(sub, sroot, sblocks)
        tailjit.load(flat, sub, soft)
        assert tailjit.pack(flat) == pytest.approx(want, abs=1e-9)


def test_the_kernel_best_response_agrees_seat_for_seat(sampled):
    """Covers subgames with merged nodes, where the two could legitimately have differed."""
    seen_sharing = 0
    for sub, sroot, sblocks, arrive, soft in sampled:
        seen_sharing += _shared(sub)
        ones = (np.ones(arrive.shape[0]), np.ones(arrive.shape[1]))
        flat = tailjit.Flat(sub, sroot, sblocks)
        for seat in (head4.PONE, head4.DEALER):
            want = float((arrive * head4.respond(sub, sblocks, sroot, seat, *ones, soft)).sum())
            tailjit.load(flat, sub, soft)
            assert tailjit.pack(flat, seat=seat) == pytest.approx(want, abs=1e-9)
    assert seen_sharing > 0, 'no merged nodes in the sample; the interesting case went untested'


def test_regret_matching_matches_the_array_version(sampled):
    """The kernel writes its own; a strategy that drifted would move every number quietly."""
    sub, sroot, sblocks, _, _ = sampled[0]
    flat = tailjit.Flat(sub, sroot, sblocks)
    rng = np.random.default_rng(3)
    flat.regret[:] = rng.normal(size=flat.regret.shape)
    for i, node in enumerate(sub):
        if node.leaf is not None:
            continue
        rows, acts = node.legal.shape
        tailjit.matching(flat.regret, flat.legal, flat.sigma, flat.roff[i], rows, acts)
        got = flat.sigma[flat.roff[i]:flat.roff[i + 1]].reshape(rows, acts)
        block = flat.regret[flat.roff[i]:flat.roff[i + 1]].reshape(rows, acts)
        assert got == pytest.approx(head4.matching(block, node.legal))


def test_scratch_stays_small(sampled):
    """
    `qbuf` is reused across nodes rather than sized per node. The summed version reached gigabytes
    on the widest subgames, which is a memory profile no live solve should carry.
    """
    for sub, sroot, sblocks, _, _ in sampled:
        flat = tailjit.Flat(sub, sroot, sblocks)
        assert flat.qbuf.nbytes < 8e6, f'{flat.qbuf.nbytes / 1e6:.1f} MB of scratch'
