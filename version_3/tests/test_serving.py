"""
The serving round trip (DESIGN.md §5.6).

§5.6 names this as the single most likely source of a silent wrong-discard bug: the solver
works in canonical space, every consumer works in real cards, and nothing in an aggregate
metric would notice if the mapping between them were wrong. So it is checked directly.

Needs the built node table and a solved policy, so it skips rather than fails when they are
absent:
    python -m version_3.src.stage1_discard.nodes
    python -m version_3.src.stage1_discard.solver
"""
import random

import numpy as np
import pytest

from version_3.src.core import cards, tables
from version_3.src.stage1_discard import nodes as nodes_module
from version_3.src.stage1_discard import solver as solver_module
from version_3.src.stage1_discard.serving import DiscardServer, pack_hand


@pytest.fixture(scope='module')
def server():
    if not nodes_module.CACHE.exists() or not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('stage-1 node table or solved policy not built')
    nodes = nodes_module.load_nodes(verbose=False)
    solution = solver_module.load_solution()
    # a seat is up against the *other* seat's discard distribution (§2.4.2)
    opponent_dists = solution['discard_dist'][::-1]
    return DiscardServer(nodes, opponent_dists, discard_weights=solution['discard_weights'])


def random_hand(rng: random.Random) -> list[int]:
    return rng.sample([int(c) for c in cards.get_deck()], 6)


# --------------------------------------------------------------------------------------
# the round trip §5.6 specifies
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(60))
def test_discards_name_cards_actually_held(server, seed):
    rng = random.Random(seed)
    hand = random_hand(rng)
    advice = server.advise(hand, is_dealer=seed % 2 == 0)

    assert len(advice.options) == tables.NUM_DISCARDS
    seen = set()
    for option in advice.options:
        assert set(option.discard) <= set(hand), 'told the player to discard cards they lack'
        assert set(option.keep) <= set(hand)
        assert set(option.discard) | set(option.keep) == set(hand)
        assert not set(option.discard) & set(option.keep)
        seen.add(tuple(sorted(option.discard)))
    assert len(seen) == tables.NUM_DISCARDS, 'the 15 discards must be distinct'


@pytest.mark.parametrize('seed', range(60))
def test_keep_matches_the_nodes_pegging_key(server, seed):
    """
    §5.6's test: re-canonicalizing the four cards left over must reproduce the node's stored
    `keep_combo_index`. This is what catches an off-by-one between node construction and
    serving in the shared `DISCARD_PAIRS` enumeration — a bug that would silently recommend
    the wrong discard and show up in no aggregate metric.
    """
    rng = random.Random(1000 + seed)
    hand = random_hand(rng)
    advice = server.advise(hand, is_dealer=True)
    node = advice.node_index

    _, source = cards.rotate_with_mapping(hand)
    by_discard = {tuple(sorted(option.discard)): option for option in advice.options}

    for slot, (left, right) in enumerate(tables.DISCARD_PAIRS):
        discard = tuple(sorted((int(source[left]), int(source[right]))))
        option = by_discard[discard]
        assert cards.rank_combo_index(option.keep) == server.nodes.keep_combo_index[node, slot]
        assert cards.rank_combo_index(option.keep) == cards.rank_combo_index(
            [c for c in hand if c not in discard]
        )


@pytest.mark.parametrize('seed', range(40))
def test_advice_ignores_the_order_cards_are_given_in(server, seed):
    rng = random.Random(2000 + seed)
    hand = random_hand(rng)
    baseline = server.advise(hand, is_dealer=True)

    shuffled = hand[:]
    rng.shuffle(shuffled)
    other = server.advise(shuffled, is_dealer=True)

    assert other.node_index == baseline.node_index
    assert set(other.best.discard) == set(baseline.best.discard)
    assert other.best.ev == pytest.approx(baseline.best.ev)


@pytest.mark.parametrize('seed', range(40))
def test_relabelling_suits_gives_the_same_evs(server, seed):
    """Two hands in one rotation class must get identical EVs, and mapped-back discards."""
    rng = random.Random(3000 + seed)
    hand = random_hand(rng)

    permutation = list(range(cards.NUM_SUITS))
    rng.shuffle(permutation)
    relabelled = [(permutation[c >> 4] << 4) | (c & 0xF) for c in hand]

    a = server.advise(hand, is_dealer=False)
    b = server.advise(relabelled, is_dealer=False)

    assert a.node_index == b.node_index
    assert [option.ev for option in a.options] == pytest.approx([option.ev for option in b.options])
    assert set(b.best.discard) <= set(relabelled)


# --------------------------------------------------------------------------------------
# the advice itself
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(40))
def test_regret_is_consistent(server, seed):
    """Goal 4: regret is `best_ev − ev`, non-negative, and zero for the recommendation."""
    rng = random.Random(4000 + seed)
    advice = server.advise(random_hand(rng), is_dealer=seed % 2 == 0)

    best_ev = advice.best.ev
    assert advice.best.regret == pytest.approx(0.0, abs=1e-9)
    for option in advice.options:
        assert option.regret >= -1e-9
        assert option.regret == pytest.approx(best_ev - option.ev)
    evs = [option.ev for option in advice.options]
    assert evs == sorted(evs, reverse=True), 'options must come back best first'


@pytest.mark.parametrize('seed', range(40))
def test_breakdown_sums_to_the_ev(server, seed):
    """§12.2's four-way split must add up to the number the decision is made on."""
    rng = random.Random(5000 + seed)
    advice = server.advise(random_hand(rng), is_dealer=seed % 2 == 0)
    for option in advice.options:
        total = option.hand_ev + option.crib_ev + option.heels_ev + option.peg_ev
        assert total == pytest.approx(option.ev, abs=1e-4)


def test_breakdown_agrees_with_the_hot_path(server):
    """
    `evaluate_breakdown` is a second implementation kept out of the hot path, so it has to be
    pinned to `evaluate_chunk` or the two will drift apart.
    """
    peg = np.zeros((cards.NUM_RANK_COMBOS, 2), dtype=np.float32)
    for seat in (0, 1):
        opponent = server.opponent_dists[seat]
        fast = server.solver.evaluate_chunk(0, 4096, seat, opponent, peg)
        split = server.solver.evaluate_breakdown(0, 4096, seat, opponent, peg)
        assert np.allclose(fast, split['total'], atol=1e-4)


def test_pack_hand_is_order_independent_and_unique(server):
    rng = random.Random(0)
    hand = random_hand(rng)
    shuffled = hand[:]
    rng.shuffle(shuffled)
    assert pack_hand(hand) == pack_hand(shuffled)
    # the server's key table must be collision-free across every node
    assert len(np.unique(server.index.keys)) == len(server.nodes)


def test_rejects_malformed_hands(server):
    rng = random.Random(0)
    hand = random_hand(rng)
    with pytest.raises(ValueError):
        server.advise(hand[:5], is_dealer=True)
    with pytest.raises(ValueError):
        server.advise(hand[:5] + [hand[0]], is_dealer=True)


def test_the_node_index_refuses_a_hand_it_does_not_hold(server):
    """
    `searchsorted` returns an insertion point, so a key that is absent comes back as its
    neighbour's position — a lookup without this check does not fail, it silently serves a
    *different hand's* policy. The ladder shipped a second copy of the index that omitted it.
    """
    import random as _random

    from version_3.src.stage1_discard.serving import NodeIndex

    index = server.index
    assert isinstance(index, NodeIndex)

    # a duplicated card cannot canonicalize to any node
    hand = [int(c) for c in cards.get_deck()][:5]
    with pytest.raises(KeyError):
        index.of_hand(hand + [hand[0]])

    # the realistic miss: a real hand handed to `of_canonical` *without* being canonicalized
    # first. That is what a caller confusing the two entry points does, and the ladder's old
    # copy answered it with whichever node happened to sort next to it.
    rng = _random.Random(11)
    for _ in range(200):
        hand = random_hand(rng)
        rotated, _source = cards.rotate_with_mapping(hand)
        if tuple(sorted(int(c) for c in rotated)) != tuple(sorted(hand)):
            with pytest.raises(KeyError):
                index.of_canonical(hand)
            break
    else:
        pytest.fail('no non-canonical hand found to test with')


def test_both_serving_paths_use_the_same_index(server):
    """The ladder's bots and the advisor must resolve a hand to the same node."""
    import random as _random

    rng = _random.Random(3)
    for _ in range(40):
        hand = random_hand(rng)
        rotated, _source = cards.rotate_with_mapping(hand)
        assert server.index.of_canonical(rotated) == server.node_index(hand)
