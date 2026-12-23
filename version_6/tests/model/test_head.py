"""
The head's tables over the private axis, and §4.4a's compaction (M9).

The claim that matters is the last one: **the support contains every holding the play can actually
reach**. A support that is too tight is the worst failure this code has available -- it drops a
branch nobody looks for and returns a number that is merely wrong -- so it is checked against an
exhaustive walk at `CRAMPED`, over every pair of holdings, rather than against a formula.

`CRAMPED` is used because it is the only reduced size where the go is both reachable and small
enough to enumerate. `MINI` cannot reach one, and `NARROW` builds the standard game's window.
"""
import numpy as np
import pytest

from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing
from version_6.src.jit import play as kernel
from version_6.src.model import head, window
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD as S


def cards_for(size, holding) -> tuple:
    """A legal holding of these ranks, taking successive suits for a repeat."""
    out, used = [], {}
    for rank in holding:
        used[rank] = used.get(rank, 0)
        out.append(rank * size.suits + used[rank])
        used[rank] += 1
    return tuple(out)


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW, S))
def test_the_ranks_of_a_class_are_the_ranks_of_the_rung_s_own_representative(size):
    """
    Index-aligned with `indexing`, because the axis is the rung's index and nothing renumbers it.

    A second enumeration here would be a second ordering, and a vector written under one and read
    under the other is wrong in a way no shape check catches.
    """
    got = head.ranks_of(size, 0)
    assert len(got) == indexing.count(size, indexing.PEGGING, size.kept)
    for at, cards in enumerate(indexing.holdings(size, indexing.PEGGING, size.kept)):
        if cards is None:
            assert got[at] is None
        else:
            assert got[at] == tuple(sorted(card // size.suits for card in cards))


def test_a_class_the_deck_cannot_deal_is_dead_before_any_history_narrows_it():
    """
    Four of a rank is a class of the index space and not a holding when the deck has three suits.

    Separated from the floors on purpose: nothing a seat does makes such a class dealable, so it is
    not a fact the play proves.
    """
    assert head.dealable(S, 0).all(), 'four suits can deal every multiset of four ranks'
    for size in (CRAMPED, NARROW):
        got = head.dealable(size, 0)
        assert not got.all()
        for at, holding in enumerate(head.ranks_of(size, 0)):
            assert got[at] == (holding is not None)


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW))
def test_the_go_mask_agrees_with_the_kernel_about_what_fits(size):
    """
    One statement of the limit (§6.5). The head branches on this and the kernel enforces it, so a
    second copy here would let the head plan a go the kernel refuses to take.
    """
    rules = tariff.rules_of(size)
    scratch = np.zeros(size.ranks, dtype=np.int64)
    for count in range(size.limit + 1):
        got = head.can_act(size, 0, count)
        for at, holding in enumerate(head.ranks_of(size, 0)):
            if holding is None:
                assert not got[at], 'a class the deck cannot deal can never act'
                continue
            hand = np.array(cards_for(size, holding), dtype=np.int64)
            assert got[at] == (kernel.playable_ranks(hand, count, rules, scratch) > 0)


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW))
def test_laying_a_rank_drops_one_card_of_it_and_leaves_the_rest(size):
    """
    **One card of the rank leaves, not every card of it.** A seat holding a pair still holds one,
    and dropping both would make that holding unreachable at the next ply -- which is a support too
    tight, found here rather than as a wrong value later.
    """
    for rank in range(size.ranks):
        step = head.descend(size, 0, rank)
        below = head.ranks_of(size, 1)
        for at, holding in enumerate(head.ranks_of(size, 0)):
            if holding is None or rank not in holding:
                assert step[at] == -1
                continue
            rest = list(holding)
            rest.remove(rank)
            assert below[step[at]] == tuple(rest)


@pytest.mark.parametrize('size', (MINI, CRAMPED))
def test_every_dealable_holding_survives_its_own_lay(size):
    """Each class has at least one rank it can shed, so the ply below is never left unreachable."""
    for at, holding in enumerate(head.ranks_of(size, 0)):
        if holding is None:
            continue
        assert any(head.descend(size, 0, rank)[at] >= 0 for rank in range(size.ranks))


def reachable(size):
    """
    Every `(node, seat, class)` the play can actually occupy, by walking every pair of holdings.

    The ground truth §4.4a's propagation is checked against: concrete hands, the real limit, and the
    real choice between a pass and a reset, with no masks involved.
    """
    nodes, root = window.build(size)
    ranks = head.ranks_of(size, 0)
    seen = [[set(), set()] for _ in nodes]
    index_of = {}

    def classify(seat_holding):
        if seat_holding not in index_of:
            index_of[seat_holding] = indexing.index_of(size, indexing.PEGGING,
                                                       cards_for(size, seat_holding))
        return index_of[seat_holding]

    def walk(at, hands, done):
        if (at, hands) in done:
            return
        done.add((at, hands))
        node = nodes[at]
        for seat in (0, 1):
            seen[at][seat].add(classify(hands[seat]))
        if node.leaf:
            return
        mine = node.turn
        playable = {rank for rank in hands[mine] if node.count + size.value(rank) <= size.limit}
        for slot, kid in enumerate(node.kids):
            if kid != window.BEYOND and node.acts[slot] in playable:
                rest = list(hands[mine])
                rest.remove(node.acts[slot])
                nxt = list(hands)
                nxt[mine] = tuple(rest)
                walk(kid, tuple(nxt), done)
        if not playable:
            answers = any(node.count + size.value(rank) <= size.limit for rank in hands[1 - mine])
            edge = node.pass_to if answers else node.reset_to
            if edge != window.BEYOND:
                walk(edge, hands, done)

    live = [holding for holding in ranks if holding is not None]
    for mine in live:
        for theirs in live:
            walk(root, (mine, theirs), set())
    return seen


def test_the_support_holds_every_holding_the_play_can_reach():
    """
    **The one claim that cannot be checked by a formula.** Exhaustive over all 14,400 pairs of
    holdings at `CRAMPED`, where a tenth of the window's nodes carry a go edge.

    A superset is correct and a subset is silently wrong, so the direction is asserted explicitly.
    Measurement says the two are equal here -- the union over paths loses nothing at this size --
    but equality is not what the compaction promises and is not what is required.
    """
    nodes, _ = window.build(CRAMPED)
    truth = reachable(CRAMPED)
    got = head.supports(CRAMPED)
    for index in range(len(nodes)):
        for seat in (head.PONE, head.DEALER):
            missing = [at for at in truth[index][seat] if not got[index][seat][at]]
            assert not missing, f'node {index} seat {seat} reaches {missing}, outside its support'


def test_the_support_drops_what_a_go_proved():
    """
    The compaction has to bite somewhere, or it is a correct no-op. At `CRAMPED` it drops two
    thirds of the window's cells, and at `MINI` -- which cannot reach a go -- it drops nothing.
    """
    assert head.saving(MINI)['cells'][0] == head.saving(MINI)['cells'][1]
    kept, full = head.saving(CRAMPED)['cells']
    assert kept < full


def test_the_compaction_is_worth_what_section_4_4a_records():
    """
    31.7% of the window's cells at four plies and 54.0% at five, which §4.4a quotes as the reason
    to carry a projection at all. A change that moves these numbers is a change to that decision.
    """
    kept, full = head.saving(S, 4)['cells']
    assert (kept, full) == (352_616_691, 516_546_303)
    kept, full = head.saving(S, 5)['cells']
    assert (kept, full) == (730_222_432, 1_588_975_570)


def test_the_first_plies_are_narrowed_by_nothing():
    """
    No go is possible before a count can exceed `limit - biggest`, so the support is full there.
    What narrows the early plies is the deck, not the play -- which is why `STANDARD` keeps all of
    them and `NARROW` does not.
    """
    by_depth = head.saving(S, 4)['by_depth']
    for depth in (0, 1, 2):
        kept, full, _ = by_depth[depth]
        assert kept == full
    assert by_depth[3][0] < by_depth[3][1], 'the third lay is the first that can strand a seat'
    assert head.saving(NARROW, 4)['by_depth'][0][0] < head.saving(S, 4)['by_depth'][0][0]
