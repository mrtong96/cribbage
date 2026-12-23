"""
The minimum field, and the one property §9.7 asks of it (DESIGN.md §4.6, §9.7).

**What a field is for at M13 is validating the ladder, not measuring skill.** version_5 answered
what skill is worth what with eighteen crossed rungs, and that answer is a finding to be read
rather than apparatus to be rebuilt. So the only thing these two bots owe is a relative strength
that is not in question -- uniform play anchors zero, and a heuristic that is clearly above it
catches a ladder reporting noise as a rating.

**The ordering is checked rather than assumed**, because "obviously stronger" is how version_4
mis-sized a field. It comes out at 47 of 48 paired games, which is far enough from even that the
ladder cannot call it a coin flip, and is what makes a ladder that *does* a broken ladder.

The rest of this file is about the prices themselves: that they are in the pone's differential,
that the heuristic reads the show through `rules/show.py` and the peg through the same primitive
the hand scores with, and that both bots play games the rules still accept.
"""
import numpy as np
import pytest

from version_6.src.bot.simple import Greedy, Uniform
from version_6.src.game import driver
from version_6.src.game.log import _faults, matches
from version_6.src.model.discard import splits
from version_6.src.rules import cards, show
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Player, Seat
from version_6.src.rules.size import NARROW, STANDARD
from version_6.src.state.solver import SolverState

PONE_DEALT = '5C 6C 7C 8C 9C TC'
DEALER_DEALT = '5D 6D 7D 8D 9D TD'


def at_discard(seat=Seat.PONE):
    """
    Six cards each and nobody thrown, which is the question `throws` answers.

    `PONE_DEALT` goes to whichever seat is asking, so the two seats can be compared on identical
    cards -- otherwise a comparison of their prices is a comparison of their hands.
    """
    mine, theirs = cards.hand(PONE_DEALT, STANDARD), cards.hand(DEALER_DEALT, STANDARD)
    pone, dealer = (mine, theirs) if seat is Seat.PONE else (theirs, mine)
    return SolverState.at_discard(STANDARD, pone, dealer).project(seat)


def after_a_five():
    """The dealer to act on a count of five, holding one card that makes fifteen and three not."""
    pone, dealer = cards.hand('5C 6C 7C 8C', STANDARD), cards.hand('TD 2D 3D 4D', STANDARD)
    play = Play(pone, dealer, STANDARD)
    play.lay(cards.parse('5C', STANDARD))
    return SolverState.of(play, (pone, dealer), ((), ()),
                          cards.parse('9H', STANDARD)).project(Seat.DEALER)


def test_uniform_prices_every_legal_action_alike():
    """The anchor is a definition, so its distribution has to be flat rather than nearly flat."""
    bot = Uniform('u')
    for state, want in ((at_discard(), len(splits(cards.hand(PONE_DEALT, STANDARD), STANDARD))),
                        (after_a_five(), 4)):
        got = bot.serve(bot.values(state), state)
        assert len(got) == want
        assert all(one == pytest.approx(1 / want) for one in got.values())


def test_greedy_lays_the_card_that_pegs_now_and_prices_it_as_the_pone_would():
    """
    The dealer's fifteen, which is where both conversions have to be right at once.

    `would_award` answers what the *dealer* gains, `pone_side` turns that into the pone's
    differential -- so the best card carries the most negative number -- and the serving rule
    takes the minimum because the seat is the dealer. Two sign flips that cancel: one missing
    and the bot plays the worst card it can find, with nothing about the hand looking wrong.
    """
    state = after_a_five()
    bot = Greedy('g')
    got = bot.values(state)
    ten = cards.parse('TD', STANDARD)
    assert got[ten] == pytest.approx(-2.0), 'the fifteen is two points to the dealer'
    assert all(got[card] == pytest.approx(0.0) for card in got if card != ten)
    assert {bot.choose(state) for _ in range(20)} == {ten}


def test_greedy_prices_a_keep_by_its_show_over_the_starters_it_cannot_account_for():
    """
    Re-derived from `rules/show.py` directly, so the bot cannot be agreeing with itself.

    The pool is `state.unseen()` -- the deck less this seat's own six -- which is the only pool a
    seat may average over. Averaging over the whole deck instead would price keeps against
    starters the seat is holding.
    """
    state = at_discard()
    got = Greedy('g').values(state)
    room = state.unseen()
    for keep, throw in splits(state.kept, STANDARD):
        want = np.mean([show.score(keep, starter, STANDARD) for starter in room])
        assert got[throw] == pytest.approx(want)
    assert max(got, key=got.get) is not None and len(got) == 15


def test_a_dealer_reads_its_own_keep_as_the_pones_loss():
    """§4.2 again, on the other half of the hand: one orientation across both questions."""
    mine = Greedy('g').values(at_discard(Seat.PONE))
    theirs = Greedy('g').values(at_discard(Seat.DEALER))
    assert set(mine) == set(theirs)
    assert all(mine[throw] == pytest.approx(-theirs[throw]) for throw in mine)


@pytest.mark.parametrize('size', [STANDARD, NARROW])
@pytest.mark.parametrize('pair', [(Greedy, Uniform), (Uniform, Greedy), (Greedy, Greedy)])
def test_a_game_between_them_is_one_the_rules_still_accept(size, pair):
    """
    The whole stack end to end: the serving rule, the driver, and the record's own checker.

    `matches` re-derives every award, the chain of boards and the winner from `rules/hand.py`,
    and has never heard of a bot -- so a bot that returned a card it did not hold, or a throw of
    the wrong size, fails here rather than producing a plausible-looking record.
    """
    one, two = pair
    record = driver.play_game(one('a', seed=1), two('b', seed=2), size, seed=5)
    assert matches(record), _faults(record)
    assert 1 <= record.length < driver.MAX_HANDS


def test_the_heuristic_is_unambiguously_stronger_than_playing_at_random():
    """
    §9.7's one requirement. Paired so the first deal is not what is being measured: each seed
    plays both seatings, and the heuristic is scored for winning as `first` and as `second`.
    """
    won, trials = 0, 24
    for seed in range(trials):
        forward = driver.play_game(Greedy('g', seed=seed), Uniform('u', seed=seed),
                                   STANDARD, seed=seed)
        back = driver.play_game(Uniform('u', seed=seed), Greedy('g', seed=seed),
                                STANDARD, seed=seed)
        won += (forward.winner is Player.FIRST) + (back.winner is Player.SECOND)
    assert won >= 2 * trials - 6, f'the heuristic won {won} of {2 * trials}'


def test_a_bot_is_replayable_from_its_seed_through_a_whole_game():
    """
    What §9.2's pair needs: reseeding a bot, rather than rebuilding it, restores the game.

    Uniform is the right bot to ask, because every one of its decisions is a draw -- a test run
    with a sharp bot would pass with the stream disconnected entirely.
    """
    def once():
        return driver.play_game(Uniform('a', seed=3), Uniform('b', seed=4), STANDARD, seed=8)

    assert once() == once()
    other = driver.play_game(Uniform('a', seed=3), Uniform('b', seed=99), STANDARD, seed=8)
    assert other != once(), 'and a different bot stream is a different game'
