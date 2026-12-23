"""
A whole game (DESIGN.md §3.1, §3.4, §9.6).

M3 is accepted on two properties, and both are here: a game **replays bit-identically** from its
record, and **identical players with the deal alternating come out symmetric**.

The second is the one worth dwelling on. §13.1 records that using a seat constant where the dealing
role was meant is silent -- the rules engine is untouched, every card is accounted for, the deal
visibly alternates, and hands score plausibly -- and version_3 found it only as two *identical* bots
finishing 126-65. §9.6 arrived at the same check independently, where a control policy against itself
pooled to 0.4997 across a symmetric set of boards. Two routes to one assertion is a good reason to
make it standing rather than remembered.
"""
import pytest

from version_5.src.game import driver, log
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat
from version_5.src.rules.size import STANDARD, Size


class Simple:
    """A player with no strategy: the driver must not care how good its players are."""

    def discard(self, state):
        return state.held[-2:]

    def choose(self, state):
        return state.legal[0]


class Last:
    """A different no-strategy player, so a matchup is not self-play."""

    def discard(self, state):
        return state.held[:2]

    def choose(self, state):
        return state.legal[-1]


def both(kind=Simple):
    return {player: kind() for player in Player}


# --- a game happens ------------------------------------------------------------------------------

def test_a_game_finishes_with_exactly_one_winner():
    for seed in range(12):
        got = driver.play_game(both(), seed=seed)
        assert got.winner is not None
        assert got.scores[got.winner] >= STANDARD.target
        assert got.scores[got.winner.other] < STANDARD.target


def test_the_deal_alternates_every_hand():
    """§3.1. The seat flips; the people do not move."""
    got = driver.play_game(both(), seed=3)
    dealers = [hand.dealer for hand in got.hands]
    assert dealers[0] is Player.FIRST
    for earlier, later in zip(dealers, dealers[1:]):
        assert later is earlier.other


def test_the_first_dealer_is_a_parameter():
    """§9.2's paired games swap exactly this, so it cannot be decided internally."""
    for first in Player:
        assert driver.play_game(both(), seed=3, first_dealer=first).hands[0].dealer is first


def test_a_game_terminates_well_inside_the_guard():
    """§3.4's argument, checked rather than trusted: every hand awards at least one point."""
    for seed in range(8):
        assert driver.play_game(both(), seed=seed).length < 40


def test_the_same_seed_deals_the_same_game():
    """Reproducibility is the precondition for every other check here (§6.7)."""
    assert log.matches(driver.play_game(both(), seed=11), driver.play_game(both(), seed=11))


def test_different_seeds_deal_different_games():
    assert not log.matches(driver.play_game(both(), seed=11), driver.play_game(both(), seed=12))


# --- M3's first acceptance: it replays -----------------------------------------------------------

@pytest.mark.parametrize('seed', range(6))
def test_a_game_replays_bit_identically_from_its_record(seed):
    """
    **Without the policies.** `replay` reads the throws and the lay order off the record and re-runs
    them through the rules, so what it checks is that the rules reproduce the awards -- which is what
    §12.7 needs for a review to be re-derivable months later against a model that has since moved.
    """
    played = driver.play_game(both(), seed=seed)
    assert log.matches(played, log.replay(played))


def test_a_replay_reproduces_the_award_order_not_only_the_totals():
    """
    §5.6 turns on order: two games with identical final scores can differ in who crossed first.
    `matches` compares sequences for that reason, so this asserts what it actually checked.
    """
    played = driver.play_game(both(), seed=4)
    again = log.replay(played)
    assert [h.awards for h in played.hands] == [h.awards for h in again.hands]
    # and the sequence really does locate the crossing: the last award of the last hand is the
    # winner's, because the hand stopped there rather than running on to the counts (§3.4)
    assert played.hands[-1].awards[-1].seat is not None
    assert sum(a.points for h in played.hands for a in h.awards
               if a.seat is Seat.PONE or a.seat is Seat.DEALER) > 0


# --- M3's second acceptance: symmetry ------------------------------------------------------------

def test_identical_players_with_the_deal_alternating_come_out_symmetric():
    """
    §13.1's check, and §9.6's. Cribbage has a real first-deal advantage, so it is alternating the
    first deal that removes it -- anything left over is a bug rather than a rule.

    A seat/role confusion hands the crib, the second count and the pegging lead to the same seat
    every hand, and nothing else about the game looks wrong. This is the cheapest thing that sees it.
    """
    wins = {player: 0 for player in Player}
    games = 400
    for seed in range(games):
        first = Player.FIRST if seed % 2 == 0 else Player.SECOND
        got = driver.play_game(both(), seed=seed, first_dealer=first)
        wins[got.winner] += 1

    rate = wins[Player.FIRST] / games
    assert abs(rate - 0.5) < 0.06, f'identical players came out {wins}, which is not symmetric'


def test_the_first_deal_is_worth_something_which_is_why_it_has_to_be_alternated():
    """
    The control for the test above: if the advantage were not real, alternating would prove nothing
    and a symmetric result would be uninformative.
    """
    games = 300
    dealt_first = sum(driver.play_game(both(), seed=seed, first_dealer=Player.FIRST).winner
                      is Player.FIRST for seed in range(games))
    assert dealt_first / games > 0.5, 'dealing first should help'


# --- an opening score (§9.6) ---------------------------------------------------------------------

def test_a_game_can_start_at_a_board():
    """
    How a claim about a thin region gets measured at all (§9.6): a game reaches the top three boards
    about once in 215, so measuring there means starting there.
    """
    got = driver.play_game(both(), seed=1, opening={Player.FIRST: 118, Player.SECOND: 117})
    assert got.length <= 3
    assert got.scores[Player.FIRST] >= 118


def test_starting_one_point_away_ends_in_a_single_hand():
    """
    §3.4 alone: a hand awards at least one point, and whichever seat takes it crosses. Structural,
    not the sampled bound version_4 quoted (§7.7).
    """
    for seed in range(20):
        got = driver.play_game(both(), seed=seed,
                               opening={Player.FIRST: 120, Player.SECOND: 120})
        assert got.length == 1


def test_a_won_board_is_refused_rather_than_played():
    with pytest.raises(ValueError, match='already a won game'):
        driver.play_game(both(), opening={Player.FIRST: STANDARD.target, Player.SECOND: 0})


def test_a_smaller_game_plays_with_the_same_driver():
    """`target` and the deck are parameters (§3.1), so a short game is a setting, not a branch."""
    short = Size(target=20)
    got = driver.play_game(both(), size=short, seed=2)
    assert got.scores[got.winner] >= short.target
    assert log.matches(got, log.replay(got))


# --- the record ----------------------------------------------------------------------------------

def test_the_record_carries_its_provenance():
    """§6.7: a log that cannot say what produced it is a record of an argument nobody can re-run."""
    got = driver.play_game(both(), seed=5)
    assert got.size is STANDARD
    assert got.seed == 5
    assert got.players[Player.FIRST] == 'Simple'
    assert got.first_dealer is Player.FIRST


def test_the_record_holds_the_decisions_not_a_verdict():
    """§13.7: store hands, not mistakes -- a verdict rots as the model improves."""
    got = driver.play_game(both(), seed=5)
    hand = got.hands[0]
    assert len(hand.laid) == 2 * STANDARD.kept
    assert set(hand.thrown) == set(SEAT_SLOTS)
    assert all(len(t) == STANDARD.thrown for t in hand.thrown.values())


def test_two_different_players_produce_a_different_game():
    assert not log.matches(driver.play_game(both(Simple), seed=9),
                           driver.play_game(both(Last), seed=9))
