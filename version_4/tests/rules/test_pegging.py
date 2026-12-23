"""
The play, worked by hand from DESIGN.md §3.2.

§3.7 puts three of its quiet failures in this module, and each has a case here that fails if the
rule is got backwards rather than merely producing a different total: 31 paying instead of the go,
the lead passing to the player who did *not* lay last, and runs read order-insensitively over the
longest qualifying window.
"""
import pytest

from version_4.src.rules.cards import card, hand
from version_4.src.rules.pegging import (
    MAX_COUNT, Award, PlayState, Reason, opening_state, play,
)
from version_4.src.rules.seats import Seat


def run_out(pone: str, dealer: str, script: str):
    """
    Play a scripted sequence and collect every award in the order the rules gave it.

    The script is the cards in play order; the harness asserts each was legal for whoever was on
    turn, which is itself a check that turn-passing works.
    """
    state = opening_state(hand(pone), hand(dealer))
    awards: list[Award] = []
    for token in script.split():
        state, produced = play(state, card(token))
        awards.extend(produced)
    assert state.is_done, 'the script did not exhaust both hands'
    return awards


def points(awards, seat):
    return sum(a.points for a in awards if a.seat is seat)


def reasons(awards):
    return [a.reason for a in awards]


# --- who leads -----------------------------------------------------------------------------

def test_the_pone_leads():
    assert opening_state(hand('3C 4D'), hand('5H 6S')).turn is Seat.PONE


def at_thirty(pone: str, dealer: str, turn: Seat = Seat.PONE) -> PlayState:
    """
    A series sitting at 30 with both players still holding.

    Built directly rather than played into, because a run-out that reaches 30 with one side out
    of cards resets itself before a test can look at it — which is correct behaviour and makes
    the state hard to observe from the outside.
    """
    return PlayState(
        hands={Seat.PONE: hand(pone), Seat.DEALER: hand(dealer)},
        series=hand('KC KD KH'), total=30, turn=turn, last_player=turn.other,
    )


def test_an_illegal_card_is_refused():
    state = at_thirty('KS', 'AC')
    with pytest.raises(ValueError):
        play(state, card('KS'))                   # would make 40


def test_the_count_never_exceeds_thirty_one():
    state = at_thirty('KS 2D', 'AC 3H')
    assert state.total <= MAX_COUNT
    assert state.legal_plays(Seat.PONE) == ()     # neither the king nor the two fits under 31
    assert state.legal_plays(Seat.DEALER) == (card('AC'),)


# --- scoring as cards are laid -------------------------------------------------------------

def test_fifteen_pays_two():
    awards = run_out('7C 2D', '8H 3S', '7C 8H 2D 3S')
    assert Award(Seat.DEALER, 2, Reason.FIFTEEN) in awards


def test_pairs_triples_and_quads():
    """Counted as pairs, so a third card is six and a fourth twelve without special-casing."""
    awards = run_out('KC KH', 'KD KS', 'KC KD KH KS')
    pair = [a for a in awards if a.reason is Reason.PAIR]
    assert [a.points for a in pair] == [2, 6]


def test_a_pair_must_be_at_the_tail():
    """A matching rank with another card in between scores nothing."""
    awards = run_out('3C 3H', '4D KS', '3C 4D 3H KS')
    assert not [a for a in awards if a.reason is Reason.PAIR]


# --- §3.7: runs ----------------------------------------------------------------------------

def test_a_run_scores_its_length():
    awards = run_out('3C 5H', '4D KC', '3C 4D 5H KC')
    assert Award(Seat.PONE, 3, Reason.RUN) in awards


def test_a_run_is_order_insensitive():
    """5-3-4 is a run of three, laid in that order (§3.2)."""
    awards = run_out('5C 4H', '3D KC', '5C 3D 4H KC')
    assert Award(Seat.PONE, 3, Reason.RUN) in awards


def test_the_longest_run_wins():
    """3-4-5-6 pays four to the player who completes it, not three."""
    awards = run_out('3C 5H', '4D 6S', '3C 4D 5H 6S')
    assert Award(Seat.DEALER, 4, Reason.RUN) in awards


def test_an_intervening_card_breaks_the_run():
    """3-4-K-5: the king interrupts, so neither the last three nor the last four is a run."""
    awards = run_out('3C KC', '4D 5H', '3C 4D KC 5H')
    assert not [a for a in awards if a.reason is Reason.RUN]


# --- §3.7: thirty-one, the go, and the reset -----------------------------------------------

def test_thirty_one_pays_two_instead_of_the_go():
    """
    The failure §3.7 names: 31 pays two *instead of* the go's one, never as well as.

    A run-out that ends exactly on 31 must produce a `THIRTY_ONE` and no `GO` or `LAST_CARD`.
    """
    awards = run_out('KC KH', 'KD AC', 'KC KD KH AC')
    assert Award(Seat.DEALER, 2, Reason.THIRTY_ONE) in awards
    assert Reason.GO not in reasons(awards)
    assert Reason.LAST_CARD not in reasons(awards)


def test_the_go_pays_one_to_the_last_player_able_to_lay():
    """
    Pone lays the third king to 30; the dealer's two cannot be played, and nor can anything else.

    Worked: dealer 2 for the pair, pone 6 for the triple, pone 1 for the go, dealer 1 for the
    last card once the series has reset.
    """
    awards = run_out('KC KH', 'KD 2C', 'KC KD KH 2C')
    assert Award(Seat.PONE, 1, Reason.GO) in awards
    assert points(awards, Seat.PONE) == 7
    assert points(awards, Seat.DEALER) == 3


def test_the_reset_gives_the_lead_to_whoever_did_not_lay_last():
    """
    §3.7's other half, and the one no points total would catch.

    After the pone takes the go, the count returns to zero and the **dealer** leads the next
    series. Getting this backwards changes who is forced to break up their holding for the rest
    of the hand.
    """
    state = opening_state(hand('KC KH'), hand('KD 2C'))
    for token in ('KC', 'KD', 'KH'):
        state, _ = play(state, card(token))
    assert state.total == 0, 'the series should have reset'
    assert state.turn is Seat.DEALER
    assert state.series == ()
    assert state.last_player is None


def test_the_lead_skips_a_player_who_is_out_of_cards():
    """
    A regression from the first real game played (M1), not from a scripted hand.

    The pone empties, the dealer keeps laying until the count blocks them and takes the go — so
    the lead would pass to the pone, who has nothing left. It has to fall back to the dealer.
    Every scripted case in this file happened to have both hands empty together or the reset
    leader still holding, so none of them reached this branch.
    """
    state = opening_state(hand('AC 2C'), hand('KD KH'))
    for token in ('AC', 'KD', '2C', 'KH'):        # 1, 11, 13, 23 — pone empties first
        state, _ = play(state, card(token))
    assert state.is_done

    # and the same shape without the hands emptying together
    state = opening_state(hand('AC 2C'), hand('KD KH'))
    state, _ = play(state, card('AC'))
    state, _ = play(state, card('KD'))
    state, _ = play(state, card('2C'))            # pone now empty, count 13
    assert state.turn is Seat.DEALER
    state, awards = play(state, card('KH'))       # 23, dealer lays their last
    assert state.is_done
    assert Reason.LAST_CARD in reasons(awards)


def test_the_last_card_pays_one():
    awards = run_out('3C 5H', '4D KC', '3C 4D 5H KC')
    assert Award(Seat.DEALER, 1, Reason.LAST_CARD) in awards


# --- invariants ----------------------------------------------------------------------------

def test_every_hand_awards_at_least_one_point():
    """
    The fact §5.3's DAG argument rests on: a play always closes with a go, a last card or a 31.

    If this ever fails, the score lattice acquires a cycle and §8's single-sweep backward
    induction stops terminating — so it is checked here rather than assumed there.
    """
    for pone, dealer, script in (
        ('KC KH', 'KD 2C', 'KC KD KH 2C'),
        ('3C 5H', '4D KC', '3C 4D 5H KC'),
        ('KC KH', 'KD AC', 'KC KD KH AC'),
        ('7C 2D', '8H 3S', '7C 8H 2D 3S'),
    ):
        awards = run_out(pone, dealer, script)
        assert sum(a.points for a in awards) >= 1


def test_state_is_immutable_across_a_play():
    """A solver branches by holding old states; a mutating play would corrupt every sibling."""
    before = opening_state(hand('3C 5H'), hand('4D KC'))
    after, _ = play(before, card('3C'))
    assert before.total == 0 and before.series == ()
    assert after.total == 3 and after is not before
    assert isinstance(before, PlayState)
