"""
One hand start to finish, and the rule with no v3 counterpart (DESIGN.md §3.4, §3.7).

M0's acceptance criteria are here: a hand plays through, and **scoring stops mid-count at 121**.
The second is the one §7.4 calls out as having no oracle — v3 never needed a hand to stop early,
so nothing can be cross-checked against it and the cases below have to stand on the rules alone.
"""
import pytest

from version_4.src.rules.cards import card, hand as cards
from version_4.src.rules.hand import (
    TARGET, Deal, Phase, award_stream, play_hand,
)
from version_4.src.rules.seats import Seat


def throw_last_two(seat: Seat, six):
    """A discard rule with no strategy in it: the rules engine does not have opinions."""
    return six[-2:]


def play_first_legal(seat: Seat, state):
    return state.legal_plays(seat)[0]


DEAL = Deal(
    pone=cards('3C 4D 5H 6S 9C TD'),
    dealer=cards('KC QD 8H 7S 2C AD'),
    starter=card('5S'),
)


def run(scores=None, target=TARGET, deal=DEAL):
    return play_hand(deal, throw_last_two, play_first_legal, scores=scores, target=target)


# --- a hand plays start to finish ----------------------------------------------------------

def test_a_hand_plays_through_and_scores_something():
    result = run()
    assert result.winner is None
    assert result.awards
    assert sum(result.gained.values()) == sum(a.points for a in result.awards)


def test_every_phase_can_be_reached():
    """A hand that nobody wins runs the play and all three shows."""
    phases = {a.phase for a in award_stream(DEAL, throw_last_two, play_first_legal)}
    assert Phase.PLAY in phases
    assert Phase.PONE_SHOW in phases
    assert {Phase.DEALER_SHOW, Phase.CRIB} & phases


def test_awards_come_in_rules_order():
    """
    The pone counts, then the dealer, then the crib — and the play precedes all three (§3.3).

    Order is not presentational here: §3.4 makes it decide games, so it is asserted directly.
    """
    order = [Phase.HEELS, Phase.PLAY, Phase.PONE_SHOW, Phase.DEALER_SHOW, Phase.CRIB]
    seen = [a.phase for a in award_stream(DEAL, throw_last_two, play_first_legal)]
    positions = [order.index(p) for p in seen]
    assert positions == sorted(positions)


def test_his_heels_goes_to_the_dealer_at_the_cut():
    jack_cut = Deal(pone=DEAL.pone, dealer=DEAL.dealer, starter=card('JS'))
    first = next(iter(award_stream(jack_cut, throw_last_two, play_first_legal)))
    assert first.phase is Phase.HEELS
    assert first.seat is Seat.DEALER
    assert first.points == 2


# --- §3.4: scoring stops the instant someone crosses ---------------------------------------

def test_the_hand_stops_the_moment_a_player_reaches_the_target():
    """
    Started one point short, the pone wins on the first award and nothing after it is scored.

    This is the rule with no v3 oracle: what matters is not the total but that the stream
    *stopped*, so the awards a real game never reached were never applied.
    """
    everything = list(award_stream(DEAL, throw_last_two, play_first_legal))
    result = run(scores={Seat.PONE: TARGET - 1, Seat.DEALER: 0})
    assert result.winner is Seat.PONE
    assert len(result.awards) < len(everything)
    assert result.awards[-1].seat is Seat.PONE


def test_a_winner_stops_the_stream_even_mid_play():
    """Crossing during the play ends the hand there — the show never happens (§3.4)."""
    result = run(scores={Seat.PONE: TARGET - 1, Seat.DEALER: 0})
    assert result.winner is Seat.PONE
    assert all(a.phase is not Phase.CRIB for a in result.awards)


def test_the_pone_can_count_out_before_the_dealer_counts():
    """
    §3.4's headline consequence, and the reason the show order is a rule rather than a habit.

    The starting score is *derived* from the stream rather than guessed, so the test asserts the
    ordering rule instead of depending on a particular deal: put the pone exactly enough points
    short that their own show carries them over, and the dealer's hand and crib are never counted
    however large they would have been.
    """
    everything = list(award_stream(DEAL, throw_last_two, play_first_legal))
    through_pone_show = [
        a for a in everything[:1 + max(
            i for i, a in enumerate(everything) if a.phase is Phase.PONE_SHOW
        )] if a.seat is Seat.PONE
    ]
    needed = sum(a.points for a in through_pone_show)

    result = run(scores={Seat.PONE: TARGET - needed, Seat.DEALER: 0})
    assert result.winner is Seat.PONE
    assert result.awards[-1].phase is Phase.PONE_SHOW
    assert not [a for a in result.awards if a.phase in (Phase.DEALER_SHOW, Phase.CRIB)]
    assert [a for a in everything if a.phase in (Phase.DEALER_SHOW, Phase.CRIB)], \
        'the dealer had points coming that the pone denied them'


def test_a_hand_nobody_wins_leaves_no_winner():
    result = run(scores={Seat.PONE: 0, Seat.DEALER: 0})
    assert result.winner is None
    assert all(score < TARGET for score in result.scores.values())


def test_reaching_the_target_exactly_wins():
    """"Reaches **or exceeds**" (§3.4) — there is no requirement to hit 121 on the nose."""
    result = run(target=1)
    assert result.winner is not None
    assert len(result.awards) == 1


# --- the deal itself -----------------------------------------------------------------------

def test_a_deal_rejects_duplicate_cards():
    with pytest.raises(ValueError):
        Deal(pone=cards('3C 4D 5H 6S 9C TD'),
             dealer=cards('3C QD 8H 7S 2C AD'),
             starter=card('5S'))


def test_a_deal_is_six_cards_each():
    with pytest.raises(ValueError):
        Deal(pone=cards('3C 4D 5H 6S 9C'), dealer=DEAL.dealer, starter=card('5S'))


def test_a_discard_must_be_held():
    def throw_a_card_not_held(seat, six):
        return cards('AS 2S')

    with pytest.raises(ValueError):
        play_hand(DEAL, throw_a_card_not_held, play_first_legal)


def test_a_discard_is_exactly_two():
    def throw_one(seat, six):
        return six[-1:]

    with pytest.raises(ValueError):
        play_hand(DEAL, throw_one, play_first_legal)
