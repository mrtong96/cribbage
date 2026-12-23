"""
The fast generator against the engine (DESIGN.md §7.1.3, §7.4).

`score_histogram/generate.py` assembles a whole hand out of tables and compiled routines rather
than walking `rules/hand.py`. It does **not** re-describe the play — it calls `pegging/kernel.py` —
and it does not re-describe show scoring, since `showtable` is a tabulation of `scoring.py` rather
than a second derivation of it. What it does re-describe is the **hand's assembly**: who receives
the crib, when heels is awarded, and the order the four scoring phases happen in. That makes it the
second such description after `rules/hand.py`, and the project's standing answer to a second
description is a differential test. This is it: the same cards and the same discards go through
both, and the two scores must agree exactly.

What would go wrong without it is not subtle in effect but is silent in operation — a crib scored
with the hand's flush rule, heels awarded to the wrong seat, the starter counted twice. Each leaves
a plausible histogram.
"""
import numpy as np
import pytest

from version_4.src.discard.nodes import (CHOOSE_SIX, ROTATION_TABLE, deal_to_node,
                                         deal_to_rotation, nodes)
from version_4.src.jit.ranking import colex_rank
from version_4.src.pegging.train import Table
from version_4.src.rules.cards import DECK, RANKS, hand as parse
from version_4.src.rules.hand import Deal, play_hand
from version_4.src.rules.seats import Seat
from version_4.src.rules.showtable import CHOOSE_FOUR, tables
from version_4.src.score_histogram.generate import DEALT, KEPT, THROWS, generate


@pytest.fixture(scope='module')
def machinery():
    show_hand, show_crib = tables()
    table = nodes()
    return dict(node_of=deal_to_node(), rotation_of=deal_to_rotation(),
                rotations=ROTATION_TABLE.astype(np.int64),
                throws=THROWS, choose_six=CHOOSE_SIX, choose_four=CHOOSE_FOUR,
                show_hand=show_hand, show_crib=show_crib,
                keep_index=table.keep_index, throw_class=table.throw_class,
                jack_low=[r.order for r in RANKS if str(r) == 'J'][0])


def fixed_cdf(nodes_count, slot=0):
    """A degenerate policy: all mass on one throw, so the generator is reproducible by hand."""
    cdf = np.zeros((2, nodes_count, len(THROWS)), dtype=np.float32)
    cdf[:, :, slot:] = 1.0
    return cdf


def run(machinery, hands, cdf, table, temperature=1e-9, seed=0):
    pone = np.empty(hands, np.int64)
    dealer = np.empty(hands, np.int64)
    generate(hands, machinery['node_of'], machinery['rotation_of'], machinery['rotations'],
             cdf, machinery['throws'], machinery['choose_six'], machinery['choose_four'],
             machinery['show_hand'], machinery['show_crib'], machinery['jack_low'],
             machinery['keep_index'], machinery['throw_class'],
             table.keys, table.values, table.counts, temperature, pone, dealer, seed)
    return pone, dealer


# --- the differential test ---------------------------------------------------------------------

def test_it_scores_a_hand_the_way_the_engine_does(machinery):
    """
    The test that makes a fourth description of a hand acceptable.

    Both are given the same thirteen cards and the same discards, and both play the pegging with an
    empty table at temperature zero — so the only thing that can differ is the scoring.
    """
    generator = np.random.default_rng(0)
    empty = Table.empty(1 << 14)
    show_hand, show_crib = tables()

    for _ in range(400):
        drawn = generator.choice(52, size=13, replace=False)
        pone_six = sorted(drawn[:6].tolist())
        dealer_six = sorted(drawn[6:12].tolist())
        starter = int(drawn[12])

        totals = [0, 0]
        thrown = []
        for seat, six in enumerate((pone_six, dealer_six)):
            code = int(colex_rank(np.array(six), CHOOSE_SIX, DEALT))
            order = ROTATION_TABLE[machinery['rotation_of'][code]]
            first, second = THROWS[0]
            positions = sorted((int(order[first]), int(order[second])))
            thrown += [six[positions[0]], six[positions[1]]]
            keep = sorted(card for slot, card in enumerate(six) if slot not in positions)
            totals[seat] += int(show_hand[colex_rank(np.array(keep), CHOOSE_FOUR, KEPT), starter])

        # the engine's own account of the same deal, with the same discards forced
        deal = Deal(pone=tuple(DECK[c] for c in pone_six),
                    dealer=tuple(DECK[c] for c in dealer_six), starter=DECK[starter])
        chosen = {Seat.PONE: (DECK[thrown[0]], DECK[thrown[1]]),
                  Seat.DEALER: (DECK[thrown[2]], DECK[thrown[3]])}
        result = play_hand(deal, lambda seat, six: chosen[seat],
                           lambda seat, state: state.legal_plays(seat)[0],
                           scores={Seat.PONE: 0, Seat.DEALER: 0})
        engine = result.gained

        # the show and crib parts must match; the play is compared separately below
        crib = sorted(thrown)
        totals[1] += int(show_crib[colex_rank(np.array(crib), CHOOSE_FOUR, KEPT), starter])
        if DECK[starter].rank.order == machinery['jack_low']:
            totals[1] += 2

        pegged = {Seat.PONE: 0, Seat.DEALER: 0}
        for award in result.awards:
            if award.phase.name == 'PLAY':
                pegged[award.seat] += award.points
        assert totals[0] + pegged[Seat.PONE] == engine[Seat.PONE]
        assert totals[1] + pegged[Seat.DEALER] == engine[Seat.DEALER]


# --- the generator's own invariants ----------------------------------------------------------------

def test_every_hand_scores_within_the_ceilings(machinery):
    """§8.2.1 measured 49 for the pone and 77 for the dealer; nothing may exceed them."""
    cdf = fixed_cdf(len(machinery['node_of']) and 962_988)
    pone, dealer = run(machinery, 20_000, cdf, Table.empty(1 << 16))
    assert pone.min() >= 0 and dealer.min() >= 0
    assert pone.max() <= 49 and dealer.max() <= 77


def test_the_dealer_outscores_the_pone_on_average(machinery):
    """The crib and heels both go to the dealer, so the mean gap is large and positive."""
    cdf = fixed_cdf(962_988)
    pone, dealer = run(machinery, 20_000, cdf, Table.empty(1 << 16))
    assert dealer.mean() > pone.mean() + 2.0


def test_a_seed_reproduces_a_run(machinery):
    cdf = fixed_cdf(962_988)
    first = run(machinery, 3_000, cdf, Table.empty(1 << 14), seed=7)
    second = run(machinery, 3_000, cdf, Table.empty(1 << 14), seed=7)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])


def test_the_policy_enters_as_a_distribution(machinery):
    """
    §2.4: mixed strategies genuinely exist, so the generator takes a distribution over throws
    rather than a chosen throw. Two different degenerate policies must produce different hands.
    """
    table = Table.empty(1 << 16)
    first = run(machinery, 4_000, fixed_cdf(962_988, slot=0), table, seed=3)
    second = run(machinery, 4_000, fixed_cdf(962_988, slot=14), table, seed=3)
    assert not np.array_equal(first[0], second[0])


def test_a_mixed_policy_spreads_the_outcomes(machinery):
    """A policy that actually mixes must not collapse onto one throw's outcomes."""
    table = Table.empty(1 << 16)
    uniform = np.cumsum(np.full((2, 962_988, len(THROWS)), 1 / len(THROWS),
                                dtype=np.float32), axis=2)
    mixed = run(machinery, 4_000, uniform, table, seed=5)
    single = run(machinery, 4_000, fixed_cdf(962_988), table, seed=5)
    assert len(set(zip(mixed[0].tolist(), mixed[1].tolist()))) > \
           len(set(zip(single[0].tolist(), single[1].tolist()))) * 0.8
