"""
The head, the table and the frozen policy against one whole-hand calculation.

Everything in `gap.py` is assembled from three pieces that were each checked separately: the tail
table, the strategy pulled out of `solved+pegging`, and the joint over keeps. Assembling them
introduces exactly the kind of mistake no aggregate would show -- a sign, an off-by-one in the
remainder map, lay points counted on the wrong seat -- so this checks the assembly against the one
thing that does not use any of it: `tail.expected` played straight through from ply one.

The identity is exact, not statistical. For a single pair of keeps,

    sum over leads and responses of  P(lead) P(response | lead) [ -lay points + table cell ]

must equal the whole hand's value under the same policy. If it does, the table is indexed right, the
lead scores nothing, the response scores for the dealer, and the remainder map lines up.

This is deliberately a handful of pairs rather than a sweep: the whole-hand value is the expensive
side, and a wrong sign is wrong on the first pair.
"""
import numpy as np
import pytest

from prototype.endgame import priors
from prototype.pegging_head import gap, head as head_mod, table, tail

PAIRS = (((0, 3, 4, 9), (1, 4, 7, 10)),
         ((4, 4, 5, 6), (0, 0, 9, 12)),
         ((2, 3, 4, 5), (2, 3, 4, 5)),
         ((9, 10, 11, 12), (0, 1, 2, 3)),
         ((0, 0, 0, 1), (9, 9, 9, 10)))


@pytest.fixture(scope='module')
def machinery():
    values = table.load()
    mask, remainder, slot = head_mod.layout()
    engine = head_mod.Head(values, np.zeros((len(mask), len(mask))), mask, remainder, slot)
    lead, answer = gap.frozen(mask)
    return engine, lead, answer, {tuple(k): i for i, k in enumerate(priors.keep_ranks())}


def test_the_head_and_the_table_compose_to_the_whole_hand(machinery):
    """
    Two plies of head plus six of frozen tail is eight plies of frozen tail. Anything else means a
    piece is misindexed.
    """
    engine, lead, answer, index = machinery

    def policy(seat, hand, series, count, opp_left, flush, said_go):
        from prototype.endgame import baseline
        return baseline.action_weights(seat, hand, series, count, opp_left, flush, said_go)

    for pone, dealer in PAIRS:
        whole = tail.expected(pone, dealer, policy)
        p, d = index[pone], index[dealer]

        built = 0.0
        for first in np.flatnonzero(engine.mask[p]):
            chance = lead[p, first]
            if chance <= 0.0:
                continue
            row = engine.remainder[p, first]
            for second in np.flatnonzero(engine.mask[d]):
                share = answer[d, first, second]
                if share <= 0.0:
                    continue
                col = engine.remainder[d, second]
                cell = engine.values[first, second, row, col]
                built += chance * share * (cell - tail.lay_points((first,), second))

        assert built == pytest.approx(whole, abs=1e-4), (
            f'{pone} vs {dealer}: head+table {built:+.4f} != whole hand {whole:+.4f}')


def test_the_frozen_strategy_is_a_distribution_over_playable_cards(machinery):
    """`gap.frozen` renormalises after masking, so both properties have to be asserted together."""
    engine, lead, answer, _ = machinery
    assert lead.sum(axis=1) == pytest.approx(np.ones(len(lead)))
    assert (lead[~engine.mask] == 0.0).all()
    for first in range(head_mod.NUM_RANKS):
        assert answer[:, first, :].sum(axis=1) == pytest.approx(np.ones(len(lead)))
        assert (answer[:, first, :][~engine.mask] == 0.0).all()
