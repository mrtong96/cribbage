"""
§9.9's pegging chain, and the properties that make it a chain rather than six bots.

**What these check is that each link adds the thing its name claims.** A rung that priced replies
but read the wrong seat's keeps, or that set traps by accident rather than by the answer term,
would still rate above the one below it and would still look like a chain. The named cases are the
ones §9.9 says fall out of the arithmetic, and a rung failing to find one has a defect that
ordering alone cannot expose.
"""
import numpy as np
import pytest

from version_5.src.ladder import pegging
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import STANDARD
from version_5.src.state.player import PlayerState

S = STANDARD
NAMES = 'A23456789TJQK'


def card(rank: str, suit: int = 0) -> int:
    return NAMES.index(rank) * S.suits + suit


def view(held, laid=(), total=0, opp=4, seat=Seat.PONE, starter=None, played=(), thrown=()):
    return PlayerState(seat=seat, held=tuple(sorted(held)), thrown=tuple(thrown), starter=starter,
                       laid=tuple(laid), gone=(), total=total, opponent_cards=opp,
                       scores=(0, 0), size=S, played=tuple(played))


def rung(name):
    uses, reads = next((u, r) for n, u, r in pegging.CHAIN if n == name)
    keeps = None if not reads else np.ones((2, S.ranks))
    return pegging.Pegger(S, uses=uses, keeps=keeps, name=name)


# --- what the seat may account for ---------------------------------------------------------------

def test_unseen_subtracts_everything_this_seat_is_entitled_to_know():
    got = view([card('5'), card('5', 1)], thrown=[card('K')], starter=card('5', 2),
               played=[card('5', 3)])
    left = pegging.unseen(got)
    assert left[NAMES.index('5')] == 0, 'all four fives are accounted for'
    assert left[NAMES.index('K')] == 3, 'one king is in this seat\'s own crib half'
    assert left[NAMES.index('9')] == 4, 'a rank nobody has seen is whole'


def test_unseen_refuses_to_account_for_more_cards_than_exist():
    """A silent negative would make a prior with negative mass and no symptom anywhere."""
    got = view([card('5'), card('5', 1), card('5', 2), card('5', 3)], played=[card('5')])
    with pytest.raises(ValueError, match='more cards accounted for'):
        pegging.unseen(got)


def test_the_deck_prior_is_a_distribution():
    got = pegging.deck_prior(view([card('5'), card('K'), card('7'), card('2')]))
    assert got.shape == (S.ranks,)
    assert got.sum() == pytest.approx(1.0)
    assert (got >= 0).all()


def test_holds_is_nothing_when_the_opponent_has_no_cards():
    """An opponent out of cards replies to nothing, and a prior saying otherwise invents a reply."""
    prior = np.full(S.ranks, 1.0 / S.ranks)
    assert pegging.holds(prior, 0).sum() == 0.0


# --- the keeps row, which is the whole of `p-read` ------------------------------------------------

def test_the_keep_prior_reads_the_opponents_row_and_not_its_own():
    """
    The regression: a two-row table broadcast instead of indexed prices the lead against the
    seat's own habits. `p-read` is the *only* rung that differs from `p-safe`, and it differs in
    this one lookup -- read the wrong row and the rung is a different policy that still rates.
    """
    keeps = np.ones((2, S.ranks))
    keeps[0, NAMES.index('K')] = 0.1      # the pone rarely keeps kings
    keeps[1, NAMES.index('2')] = 0.1      # the dealer rarely keeps twos
    hand = [card('5'), card('9'), card('J'), card('3')]

    asked = pegging.keep_prior(view(hand, seat=Seat.DEALER), keeps)
    assert asked[NAMES.index('K')] < asked[NAMES.index('Q')], \
        'a dealer asks about the pone, whose kings are rare'
    asked = pegging.keep_prior(view(hand, seat=Seat.PONE), keeps)
    assert asked[NAMES.index('2')] < asked[NAMES.index('4')], \
        'a pone asks about the dealer, whose twos are rare'


def test_the_keep_prior_is_still_a_distribution():
    keeps = np.linspace(0.3, 1.0, S.ranks)
    got = pegging.keep_prior(view([card('5'), card('9'), card('J'), card('3')]), keeps)
    assert got.sum() == pytest.approx(1.0)


# --- the chain, link by link ----------------------------------------------------------------------

def test_every_priced_rung_takes_a_fifteen_that_the_highest_card_passes_up():
    """
    §9.9's motivating case. `p-high` plays the king at a count of ten holding `5C KH`; every rung
    that prices a lay takes the five. If this fails the chain is not measuring what it claims.
    """
    got = view([card('5'), card('K', 2)], laid=[NAMES.index('T')], total=10, opp=3)
    for name, _, _ in pegging.CHAIN:
        assert rung(name).choose(got) == card('5'), f'{name} passed up a fifteen'


def test_greedy_always_takes_the_most_points_on_offer():
    """`p-greedy` is defined as the argmax of `would_award`, so it may not disagree with one."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        hand = [int(one) for one in rng.permutation(S.deck)[:S.kept]]
        laid = [int(one) for one in rng.permutation(S.ranks)[:2]]
        total = sum(min(one + 1, 10) for one in laid)
        if total > S.limit - 1:
            continue
        got = view(hand, laid=laid, total=total, opp=3)
        if len(got.legal) < 2:
            continue
        best = max(got.would_award(one)[0] for one in got.legal)
        assert got.would_award(rung('p-greedy').choose(got))[0] == best


def test_pricing_the_reply_is_what_declines_the_five_lead():
    """
    `p-greedy` cannot tell four scoreless leads apart; `p-safe` can, and the five is the worst.

    The maxim is nowhere in the code -- it is `E[their reply]` over the unseen deck, which is
    0.745 for a five against 0.118 for an ace through a four.
    """
    got = view([card('5'), card('3', 1), card('7', 2), card('K', 3)])
    assert rung('p-safe').choose(got) != card('5')
    assert {rung('p-greedy').choose(got)} <= set(got.legal), 'greedy is indifferent, not wrong'


def test_the_answer_term_is_what_finds_the_seven_holding_a_six():
    """
    The case that isolates one link. Holding `6D 7C TH QS`, every lead is worth the same to
    `p-safe` -- none of them can be fifteened and none can be run onto -- so the rung is blind.
    `p-setup` leads the seven, because their eight takes fifteen and leaves the run.
    """
    got = view([card('6', 1), card('7'), card('T', 2), card('Q', 3)])
    assert rung('p-setup').choose(got) == card('7'), 'the trap was not found'


def test_the_answer_term_is_what_leads_into_a_pair_it_holds():
    """Their pair is two and the pair royal is six, so the bait is worth taking."""
    got = view([card('4'), card('4', 1), card('9', 2), card('Q', 3)])
    assert rung('p-setup').choose(got) in (card('4'), card('4', 1))


def test_the_closing_term_prefers_a_count_they_probably_cannot_play_onto():
    """
    "Make the total close to thirty-one" as the thing it actually is: the chance of a go.

    Both lays here score nothing and neither sets a trap, so `p-setup` is indifferent and only the
    closing term separates them -- the lay leaving twenty-eight is one a five or less can answer,
    and the one leaving thirty leaves only an ace.
    """
    got = view([card('2'), card('4')], laid=[NAMES.index('K'), NAMES.index('K'),
                                             NAMES.index('6')], total=26, opp=2)
    assert rung('p-endgame').choose(got) == card('4'), 'the go was not priced'


# --- the properties every rung has ---------------------------------------------------------------

@pytest.mark.parametrize('name', [one for one, _, _ in pegging.CHAIN])
def test_a_rung_only_ever_lays_a_legal_card(name):
    one = rung(name)
    for seed in range(60):
        rng = np.random.default_rng(seed)
        hand = [int(c) for c in rng.permutation(S.deck)[:S.kept]]
        laid = [int(c) for c in rng.permutation(S.ranks)[:2]]
        total = sum(min(r + 1, 10) for r in laid)
        if total > S.limit - 1:
            continue
        got = view(hand, laid=laid, total=total, opp=3)
        if not got.legal:
            continue
        assert one.choose(got) in got.legal


@pytest.mark.parametrize('name', [one for one, _, _ in pegging.CHAIN])
def test_a_forced_lay_is_made_without_pricing_anything(name):
    """One legal card is not a decision, and pricing it would cost a rollout for nothing."""
    got = view([card('A')], laid=[NAMES.index('K'), NAMES.index('K'), NAMES.index('T')], total=30)
    assert rung(name).choose(got) == card('A')


@pytest.mark.parametrize('name', [one for one, _, _ in pegging.CHAIN])
def test_a_rung_is_deterministic_at_temperature_zero(name):
    """§9.1: how a policy is served is part of the policy, and zero temperature is an argmax."""
    got = view([card('5'), card('3', 1), card('7', 2), card('K', 3)])
    one = rung(name)
    assert len({one.choose(got) for _ in range(20)}) == 1


def test_the_chain_is_named_once_and_in_order():
    assert [name for name, _, _ in pegging.CHAIN] == \
        ['p-greedy', 'p-safe', 'p-read', 'p-setup', 'p-endgame']
    seen = [set(uses) for _, uses, _ in pegging.CHAIN]
    assert seen[0] < seen[1] and seen[1] == seen[2] and seen[2] < seen[3] and seen[3] < seen[4], \
        'each link adds a term, except p-read which adds a prior rather than a term'


def test_the_keeps_prior_is_cumulative_once_the_chain_picks_it_up():
    """
    **The regression, and it had the wrong sign rather than the wrong size.**

    A link is worth what it *adds*. When the keeps flag lived outside `CHAIN`, `p-read` read the
    prior and `p-setup` silently dropped it, so the measured `p-read -> p-setup` link was "lose
    the keeps, gain the answer term" and came out negative over 200,000 pairs. Nothing looked
    wrong: the rungs still ordered and the fit still converged.
    """
    reads = [r for _, _, r in pegging.CHAIN]
    assert reads == [False, False, True, True, True], \
        'once a rung reads the keeps, every rung above it must keep reading them'
    at = reads.index(True)
    assert all(reads[at:]), 'the chain dropped a term it had already added'
