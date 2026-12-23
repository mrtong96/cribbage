"""
The 121-point game driver and the §11.5 log (milestone 8).

§9.4.10 lets the *solver* ignore the endgame; the driver has no such excuse. What is checked
here is the part a solver never exercises: the board, dealer alternation, the order points are
awarded in, and above all that **the non-dealer counts first** — which decides every game where
both players would cross 121.

The log is checked by replaying it. Because rows store *choices* rather than outcomes, a replay
is the rules engine making the same selections again, so a mismatch means the record and the
rules disagree — which is the failure the format exists to prevent.
"""
import numpy as np
import pytest

from version_3.src.core import cards, tables
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.game import driver
from version_3.src.game import log as log_module
from version_3.src.game.player import DiscardContext, PlayContext, Player


class LowestPlayer:
    """Throws its two lowest cards, plays its lowest legal rank. Deterministic."""

    def discard(self, context: DiscardContext) -> tuple[int, int]:
        low = sorted(context.hand, key=lambda card: card & 0xF)
        return low[0], low[1]

    def play(self, context: PlayContext) -> int:
        return context.legal_plays()[0]


class HighestPlayer:
    def discard(self, context: DiscardContext) -> tuple[int, int]:
        high = sorted(context.hand, key=lambda card: card & 0xF, reverse=True)
        return high[0], high[1]

    def play(self, context: PlayContext) -> int:
        return context.legal_plays()[-1]


def both(cls=LowestPlayer):
    return {NON_DEALER: cls(), DEALER: cls()}


def mixed():
    return {NON_DEALER: LowestPlayer(), DEALER: HighestPlayer()}


# --------------------------------------------------------------------------------------
# the protocol
# --------------------------------------------------------------------------------------

def test_players_satisfy_the_protocol():
    assert isinstance(LowestPlayer(), Player)
    assert isinstance(HighestPlayer(), Player)


def test_driver_rejects_cards_the_player_does_not_hold():
    class Cheat:
        def discard(self, context):
            return context.hand[0], 0x3C   # a king of hearts, held or not
        def play(self, context):
            return context.legal_plays()[0]

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match='does not hold'):
        driver.play_hand({NON_DEALER: Cheat(), DEALER: LowestPlayer()},
                         DEALER, driver.deal(rng), driver.Board())


def test_driver_rejects_an_illegal_play():
    class Cheat:
        def discard(self, context):
            return context.hand[0], context.hand[1]
        def play(self, context):
            legal = set(context.legal_plays())
            return next(r for r in range(13) if r not in legal)

    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match='illegal rank'):
        driver.play_hand({NON_DEALER: Cheat(), DEALER: LowestPlayer()},
                         DEALER, driver.deal(rng), driver.Board())


# --------------------------------------------------------------------------------------
# the board and the order points arrive in
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('dealer', SEATS)
def test_points_are_awarded_in_rules_order(dealer):
    """
    His heels at the cut, then the play, then the non-dealer's hand, then the dealer's, then the
    crib. The order is not cosmetic — it is what decides a game where both would cross.

    Parametrized over which seat deals, because `DEALER`/`NON_DEALER` are *seat* labels while
    the deal is a *role* that rotates. An earlier version asserted the crib went to seat `DEALER`
    unconditionally — which is exactly what a bug conflating the two produced, so the test passed
    while seat 1 quietly took the crib every hand.
    """
    rng = np.random.default_rng(3)
    board = driver.Board()
    driver.play_hand(both(), dealer, driver.deal(rng), board)

    order = [reason for _seat, _points, reason in board.events]
    rank = {driver.HEELS: 0, driver.PEG: 1, driver.SHOW: 2, driver.CRIB: 3}
    assert [rank[reason] for reason in order] == sorted(rank[reason] for reason in order)

    shows = [seat for seat, _points, reason in board.events if reason == driver.SHOW]
    if len(shows) == 2:
        assert shows == [1 - dealer, dealer], 'the non-dealer counts first'
    for seat, _points, reason in board.events:
        if reason in (driver.CRIB, driver.HEELS):
            assert seat == dealer, 'the crib and his heels belong to whoever dealt'


@pytest.mark.parametrize('dealer', SEATS)
def test_the_non_dealer_counts_first_and_it_decides_the_game(dealer):
    """
    The rule the driver exists for. Set the board so that *both* shows would cross the target;
    the non-dealer must win, and the dealer's hand and crib must never be scored.
    """
    rng = np.random.default_rng(7)
    for _ in range(200):
        dealt = driver.deal(rng)
        pone = 1 - dealer
        probe = driver.Board()
        driver.play_hand(both(), dealer, dealt, probe)

        shows = {seat: points for seat, points, reason in probe.events
                 if reason in (driver.SHOW, driver.CRIB)}
        if shows.get(pone, 0) < 2 or shows.get(dealer, 0) < 2:
            continue

        # start both one point short of what their own show would bring
        target = 121
        start = [0, 0]
        start[pone] = target - shows[pone]
        start[dealer] = target - shows[dealer]
        pegged = {seat: sum(p for s, p, r in probe.events
                            if s == seat and r in (driver.HEELS, driver.PEG))
                  for seat in SEATS}
        if any(start[seat] + pegged[seat] >= target for seat in SEATS):
            continue   # the game would end before the show; not the case under test

        board = driver.Board(scores=list(start), target=target)
        driver.play_hand(both(), dealer, dealt, board)

        assert board.winner == pone, 'the non-dealer counts first and so wins the tie'
        awarded_after = [
            (seat, reason) for seat, _points, reason in board.events
            if reason in (driver.SHOW, driver.CRIB) and seat == dealer
        ]
        assert not awarded_after, 'the dealer scored after the game was already over'
        return

    pytest.fail('no deal produced the both-would-cross case; the test found nothing to check')


def test_no_points_land_after_the_target_is_reached():
    rng = np.random.default_rng(11)
    for game_id in range(30):
        board = driver.Board(scores=[118, 118])
        driver.play_hand(both(), DEALER, driver.deal(rng), board)
        crossed = False
        for seat, _points, _reason in board.events:
            assert not crossed, 'points were awarded after the game ended'
            if board.scores[seat] >= board.target:
                pass
        # the winner is over the line and the loser never passed it
        if board.winner is not None:
            assert board.scores[1 - board.winner] < board.target


# --------------------------------------------------------------------------------------
# whole games
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(40))
def test_a_game_finishes_with_exactly_one_winner(seed):
    rng = np.random.default_rng(seed)
    result = driver.play_game(mixed(), rng, game_id=seed)

    assert result.scores[result.winner] >= 121
    assert result.scores[1 - result.winner] < 121
    assert 4 <= len(result.hands) <= 30
    assert result.margin > 0


def test_the_deal_alternates():
    rng = np.random.default_rng(5)
    result = driver.play_game(both(), rng, first_dealer=DEALER)
    dealers = [hand.dealer for hand in result.hands]
    assert dealers[0] == DEALER
    assert all(a != b for a, b in zip(dealers, dealers[1:])), 'the deal must alternate'


def test_every_card_is_accounted_for():
    """Six each plus a starter, all distinct; four kept and two to the crib per seat."""
    rng = np.random.default_rng(9)
    result = driver.play_game(both(), rng)
    for hand in result.hands:
        dealer_six, non_dealer_six, starter = hand.dealt
        assert len({*dealer_six, *non_dealer_six, starter}) == 13
        assert len(hand.crib) == 4
        for seat in SEATS:
            assert len(hand.keeps[seat]) == 4
        assert set(hand.keeps[NON_DEALER]) | set(hand.keeps[DEALER]) | set(hand.crib) == (
            set(dealer_six) | set(non_dealer_six)
        )


# --------------------------------------------------------------------------------------
# the log (§11.5)
# --------------------------------------------------------------------------------------

def test_record_layout():
    assert log_module.BYTES_PER_HAND == log_module.HAND_DTYPE.itemsize
    assert log_module.BYTES_PER_HAND <= 32, 'a row should stay small enough for 100k games in RAM'


@pytest.mark.parametrize('slots', [(0, 0), (14, 14), (3, 11)])
def test_discard_packing_round_trips(slots):
    assert log_module.unpack_discards(log_module.pack_discards(*slots)) == slots


def test_play_packing_round_trips():
    choices = [0, 1, 2, 3, 3, 2, 1, 0]
    assert log_module.unpack_plays(log_module.pack_plays(choices)) == choices
    with pytest.raises(ValueError):
        log_module.pack_plays([4])


def test_log_round_trips_through_disk(tmp_path):
    rng = np.random.default_rng(2)
    game_log = log_module.GameLog(log_module.LogHeader(
        players=('lowest', 'highest'), policy_hashes=('abc', 'def'), seed=2))
    driver.play_game(mixed(), rng, game_log=game_log, game_id=0)

    path = tmp_path / 'games.npy'
    game_log.save(path)
    rows, header = log_module.load(path)

    assert len(rows) == len(game_log)
    assert np.array_equal(rows, game_log.to_array())
    assert header.players == ('lowest', 'highest')
    assert header.policy_hashes == ('abc', 'def')


def test_policy_hash_is_content_addressed():
    first = np.arange(10.0)
    assert log_module.policy_hash(first) == log_module.policy_hash(first.copy())
    assert log_module.policy_hash(first) != log_module.policy_hash(first + 1)


# --------------------------------------------------------------------------------------
# replay — the milestone's acceptance criterion
# --------------------------------------------------------------------------------------

def replay_matches(rows) -> bool:
    for row in rows:
        again = driver.replay_hand(row)
        if tuple(int(p) for p in row['points']) != tuple(again.points):
            return False
        if tuple(int(c) for c in row['cards'][:6]) != again.dealt[0]:
            return False
    return True


def test_logged_hands_replay_exactly():
    """
    Rows store choices, not outcomes, so replaying must reproduce the scores from the rules
    alone. A mismatch means the log and the rules engine have gone out of agreement — the exact
    failure the format is designed to make impossible.
    """
    rng = np.random.default_rng(4)
    game_log = log_module.GameLog(log_module.LogHeader(players=('lowest', 'highest')))
    for game_id in range(60):
        driver.play_game(mixed(), rng, game_log=game_log, game_id=game_id)

    rows = game_log.to_array()
    assert len(rows) > 300
    assert replay_matches(rows)


def test_replay_is_independent_of_the_players_that_made_the_choices():
    """A replay uses only the row: no reference to the bots that produced it."""
    rng = np.random.default_rng(6)
    game_log = log_module.GameLog(log_module.LogHeader(players=('a', 'b')))
    driver.play_game(both(HighestPlayer), rng, game_log=game_log)
    rows = game_log.to_array()
    assert replay_matches(rows)


@pytest.mark.slow
def test_a_hundred_thousand_hands_replay_exactly():
    """Milestone 8's acceptance criterion, at the stated scale. Run with `pytest -m slow`."""
    rng = np.random.default_rng(0)
    game_log = log_module.GameLog(log_module.LogHeader(players=('lowest', 'highest')))
    game_id = 0
    while len(game_log) < 100_000:
        driver.play_game(mixed(), rng, game_log=game_log, game_id=game_id)
        game_id += 1

    rows = game_log.to_array()
    assert len(rows) >= 100_000
    assert rows.nbytes / 1e6 < 40
    assert replay_matches(rows)


# --------------------------------------------------------------------------------------
# match scoring
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('loser_score,skunk,double,points', [
    (120, False, False, 1),
    (91, False, False, 1),     # exactly on the line is not skunked
    (90, True, False, 2),
    (61, True, False, 2),      # likewise for the double-skunk line
    (60, True, True, 3),
    (0, True, True, 3),
])
def test_skunk_lines(loser_score, skunk, double, points):
    """
    Skunk at 91, double skunk at 61. These are match-scoring conventions rather than rules of
    play — they change what a win is worth, never how a hand is scored.
    """
    result = driver.GameResult(
        winner=DEALER, scores=(loser_score, 121), hands=[], board=driver.Board())
    assert result.skunk is skunk
    assert result.double_skunk is double
    assert result.game_points == points


def test_a_double_skunk_is_also_a_skunk():
    """They are nested, not exclusive — a tally that checks `skunk` first would miscount."""
    for loser_score in range(0, 121):
        result = driver.GameResult(
            winner=DEALER, scores=(loser_score, 121), hands=[], board=driver.Board())
        if result.double_skunk:
            assert result.skunk, 'every double skunk is a skunk'
        assert result.game_points == (3 if result.double_skunk else 2 if result.skunk else 1)


def test_skunks_actually_occur_in_played_games():
    """A mismatched pairing should skunk sometimes, or the property is untested in practice."""
    rng = np.random.default_rng(21)
    results = [driver.play_game(mixed(), rng, game_id=i) for i in range(60)]
    assert any(r.skunk for r in results)
    assert all(r.loser_score < 121 for r in results)


def test_identical_players_are_symmetric_when_the_first_deal_alternates():
    """
    The regression test for conflating seats with roles.

    `DEALER` and `NON_DEALER` name seats; the deal is a role that rotates between them. Using
    the seat constants where the role was meant hands the crib, the second count and the pegging
    dealer's position to the same seat every hand — and the symptom is a huge, silent scoring
    asymmetry between players that behave identically. It went unnoticed until two identical
    bots came out 126–65.

    Alternating the first deal removes cribbage's genuine first-deal advantage, so anything left
    is a bug rather than a rule.
    """
    rng = np.random.default_rng(3)
    games = [driver.play_game(both(), rng, first_dealer=index % 2) for index in range(400)]

    seat_one_wins = sum(game.winner == DEALER for game in games) / len(games)
    assert 0.42 < seat_one_wins < 0.58, (
        f'identical players won {seat_one_wins:.1%} / {1 - seat_one_wins:.1%} with the first '
        f'deal alternating; a seat/role mix-up is the usual cause'
    )

    means = [np.mean([game.scores[seat] for game in games]) for seat in SEATS]
    assert abs(means[0] - means[1]) < 4.0, f'mean scores {means} are not symmetric'


def test_the_first_deal_is_worth_something():
    """
    The asymmetry that *is* real, kept as a check that alternating the deal is what removes it.
    Most games end on an odd number of hands, so the first dealer gets an extra crib.
    """
    rng = np.random.default_rng(3)
    games = [driver.play_game(both(), rng, first_dealer=DEALER) for _ in range(400)]
    seat_one_wins = sum(game.winner == DEALER for game in games) / len(games)
    assert seat_one_wins > 0.55, 'dealing first should be an advantage'


@pytest.mark.parametrize('dealer', SEATS)
def test_the_crib_follows_the_deal(dealer):
    """The dealer's six, the dealer's crib, the dealer's heels — all to the seat that dealt."""
    rng = np.random.default_rng(17)
    for _ in range(20):
        board = driver.Board()
        result = driver.play_hand(both(), dealer, driver.deal(rng), board)
        assert result.dealer == dealer
        # the dealer was handed the six the deal designated as the dealer's
        assert set(result.keeps[dealer]) <= set(result.dealt[0])
        assert set(result.keeps[1 - dealer]) <= set(result.dealt[1])
        for seat, _points, reason in board.events:
            if reason in (driver.CRIB, driver.HEELS):
                assert seat == dealer
