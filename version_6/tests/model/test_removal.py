"""
Card removal between the seats (DESIGN.md §4.6b, `model/removal.py`): the pair weight is the deal,
the leaves carry it per pair, the two-against-one kernel chooses on each class's own belief, and
off it is the two-deck window bit for bit.
"""
import itertools
from collections import Counter
from math import comb

import numpy as np
import pytest

from version_6.src.jit import indexing
from version_6.src.jit.cards import rank_of
from version_6.src.model import alternate, boundary, removal, solver
from version_6.src.rules.cards import deck_of
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import CRAMPED


@pytest.fixture(scope='module')
def windows():
    """`(flat, two-deck tabulate, one-deck tabulate)` at `CRAMPED`, sharing one layout."""
    flat, plain = alternate.window_of(CRAMPED, 5)
    joint = boundary.Tabulated(flat.layout, removal=True)
    return flat, plain, joint


@pytest.fixture(scope='module')
def warm(windows):
    """A one-deck solve some way in, for a belief and a strategy that are not uniform."""
    flat, _, joint = windows
    fast = solver.Compiled(flat, {}, tabulate=joint, dtype=np.float64)
    for _ in range(40):
        fast.iterate()
    return fast


def test_the_pair_weight_is_one_deck_dealing_both_keeps():
    """
    Against every dealer keep dealt from what four sampled pone keeps leave: `P(d | p) / P(d)`
    is `c(p, d)` times the one constant `Z` absorbs.
    """
    size = CRAMPED
    deck = deck_of(size)
    ranks = lambda hand: tuple(sorted(int(rank_of(card, size.suits)) for card in hand))
    alone = Counter(ranks(hand) for hand in itertools.combinations(deck, size.kept))
    n = sum(alone.values())
    constant = comb(len(deck), size.kept) / comb(len(deck) - size.kept, size.kept)
    rng = np.random.default_rng(3)
    hands = list(itertools.combinations(deck, size.kept))
    for at in rng.choice(len(hands), 4, replace=False):
        mine = hands[int(at)]
        rest = [card for card in deck if card not in mine]
        given = Counter(ranks(hand) for hand in itertools.combinations(rest, size.kept))
        m = sum(given.values())
        p = removal.whole(size, size.kept, [_class_of(size, ranks(mine))], ())
        for theirs, count in given.items():
            d = removal.whole(size, size.kept, [_class_of(size, theirs)], ())
            want = (count / m) / (alone[theirs] / n)
            assert removal.pair(size, p, d)[0, 0] * constant == pytest.approx(want, rel=1e-12)


def _class_of(size, ranks):
    for at, holding in enumerate(indexing.holdings(size, indexing.PEGGING, len(ranks))):
        if holding is not None and tuple(sorted(c // size.suits for c in holding)) == ranks:
            return at
    raise AssertionError(ranks)


def test_off_the_kernel_is_the_two_deck_one(windows, warm):
    """With the per-class belief switched off, a one-deck tabulate resolves exactly as before."""
    _, plain, joint = windows
    before = np.zeros_like(warm.leafv)
    plain.resolve(warm.belief, before)
    keep = joint.k_at
    try:
        joint.k_at = np.full_like(keep, -1)
        after = np.zeros_like(warm.leafv)
        joint.resolve(warm.belief, after)
    finally:
        joint.k_at = keep
    assert np.array_equal(before, after)
    assert plain.pair.size == 0 and (plain.k_at < 0).all(), 'off by default'
    mine = np.zeros_like(warm.leafv)
    joint.resolve(warm.belief, mine)
    assert (mine != before).any(), 'the belief moves some choice, or this tests nothing'


def test_each_two_card_class_chooses_on_its_own_belief(windows, warm):
    """
    Every row of a sampled leaf against `boundary.values_at` -- the leaf-at-a-time path -- handed
    that class's own belief: the one-card reach times the class's pair weight.
    """
    flat, _, joint = windows
    size, lay = CRAMPED, flat.layout
    got = np.zeros_like(warm.leafv)
    joint.resolve(warm.belief, got)
    room = boundary.room_for(size)
    leaves = [index for index, node in enumerate(lay.nodes) if node.leaf]
    ones = indexing.count(size, indexing.PEGGING, 1)
    rng = np.random.default_rng(0)
    rows = 0
    for at in rng.permutation(len(leaves)):
        told = int(joint.told[at])
        if told < 0:
            continue
        index, node = leaves[at], lay.nodes[leaves[at]]
        belief = np.zeros(ones)
        belief[np.flatnonzero(lay.keep[index][told])] = warm.belief[told, lay.rows(index, told)]
        pone = np.flatnonzero(lay.keep[index][PONE])
        dealer = np.flatnonzero(lay.keep[index][DEALER])
        base = int(joint.base_at[at])
        block = got[base:base + pone.size * dealer.size].reshape(pone.size, dealer.size)
        holder = 1 - told
        for r, p in enumerate((pone if holder == PONE else dealer)[:4]):
            weights = list(boundary.flat_weights(size))
            start = int(joint.k_at[at]) + int(p) * ones
            weights[1] = belief * joint.kw[start:start + ones]
            want = boundary.values_at(size, node, tuple(weights), room)[np.ix_(pone, dealer)]
            have, need = (block[r], want[r]) if holder == PONE else (block[:, r], want[:, r])
            assert np.array_equal(have, need), (index, p)
            rows += 1
        if rows >= 60:
            break
    assert rows >= 60


def test_pair_values_come_back_given_the_pair(windows, warm):
    """
    `pair_values` from the weighted leaves equals `pair_values` from the same leaves with the
    weight divided out cell by cell -- which holds only if every cell carries its own pair's
    weight, the same at every leaf the pair reaches.
    """
    flat, _, joint = windows
    weighted = np.array(warm.leafv, copy=True)
    try:
        given = warm.pair_values(dtype=np.float64)
        cells = joint.pair * warm.scale
        warm.leafv[:cells.size] = np.where(cells > 0, weighted[:cells.size] / np.where(
            cells > 0, cells, 1.0), 0.0)
        joint_root, warm.joint = warm.joint, None
        try:
            plain = warm.pair_values(dtype=np.float64)
        finally:
            warm.joint = joint_root
    finally:
        warm.leafv[:] = weighted
    live = joint_root > 0
    assert live.mean() < 1.0, 'some pairs are no deal, or the weight is doing nothing'
    #: `pair` is stored float32, as the tabulate's own stores are: 6e-8 relative on values
    #: of a dozen points is the tolerance, and a wrong mapping misses by whole points
    assert given[live] == pytest.approx(plain[live], rel=1e-6, abs=1e-6)
    assert (given[~live] == 0.0).all()
    value = warm.value_with(warm.sigma)
    assert value == pytest.approx(
        float(warm.prior[PONE] @ (given * joint_root * warm.scale) @ warm.prior[DEALER]),
        abs=1e-9)


def test_a_one_deck_solve_converges_in_its_own_game(windows, warm):
    """`epsilon` is read in the game being solved, and is a best response's gap there."""
    pone, dealer, _ = warm.exploitability()
    assert pone >= -1e-9 and dealer >= -1e-9
    assert warm.scale is not None and warm.joint.shape == (
        int(windows[0].wid[windows[0].root, PONE]), int(windows[0].wid[windows[0].root, DEALER]))


def test_a_one_deck_run_refuses_a_two_deck_window(windows):
    flat, plain, _ = windows
    with pytest.raises(ValueError, match='two decks'):
        alternate.alternate(CRAMPED, rounds=1, steps=1, window=(flat, plain), removal=True)


def test_the_thirteen_cuts_weight_the_deals_exactly_as_the_blind_game_does():
    """
    Given both keeps the cut is uniform over the rest, so summed over its rank the starter factor
    is the constant `N - 8` (§4.6b's per-cut heads): no deal gains or loses weight overall.
    """
    size = CRAMPED
    every = removal.counts(size, size.kept)
    blind = removal.pair(size, every, every)
    over = sum(removal.pair(size, every, every, starter) for starter in range(size.ranks))
    left = size.ranks * size.suits - 2 * size.kept
    np.testing.assert_allclose(over, left * blind, rtol=1e-12, atol=0.0)


def test_a_cut_rank_the_two_keeps_exhaust_cannot_be_the_starter():
    size = CRAMPED
    every = removal.counts(size, size.kept)
    got = removal.pair(size, every, every, 0)
    used = every[:, 0][:, None] + every[:, 0][None, :]
    assert (got[used >= size.suits] == 0.0).all()
    blind = removal.pair(size, every, every)
    np.testing.assert_allclose(got, blind * np.maximum(size.suits - used, 0), rtol=1e-12)


def test_conditioning_the_window_reweights_every_leaf_and_the_root(windows):
    """
    One window serves every cut: `condition` rewrites the leaf weights, the two-against-one belief
    and -- through the tabulate -- the solve's `joint`, and conditioning on nothing is the blind
    window bit for bit.
    """
    flat, _, joint = windows
    blind = (joint.pair.copy(), joint.kw.copy(), joint.k_at.copy(),
             solver.Compiled(flat, {}, tabulate=joint, dtype=np.float64).joint)
    left = CRAMPED.ranks * CRAMPED.suits - 2 * CRAMPED.kept
    pair, kw, root = 0.0, 0.0, 0.0
    try:
        for starter in range(CRAMPED.ranks):
            joint.condition(flat.layout, starter)
            assert joint.starter == starter
            np.testing.assert_array_equal(joint.k_at, blind[2])
            pair = pair + joint.pair.astype(np.float64)
            kw = kw + joint.kw
            root = root + solver.Compiled(flat, {}, tabulate=joint, dtype=np.float64).joint
    finally:
        joint.condition(flat.layout, None)
    np.testing.assert_allclose(pair, left * blind[0], rtol=1e-5)
    np.testing.assert_allclose(kw, left * blind[1], rtol=1e-12)
    np.testing.assert_allclose(root, left * blind[3], rtol=1e-12)
    np.testing.assert_array_equal(joint.pair, blind[0])
    np.testing.assert_array_equal(joint.kw, blind[1])


def test_a_two_deck_window_refuses_a_starter(windows):
    flat, plain, _ = windows
    with pytest.raises(ValueError, match='one-deck'):
        plain.condition(flat.layout, 0)
    with pytest.raises(ValueError, match='two decks'):
        boundary.Tabulated(flat.layout, starter=0)
