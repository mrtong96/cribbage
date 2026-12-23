"""
What a game record promises, and each way it can stop keeping it (DESIGN.md §6.7, §12.7).

**A record is only worth what re-running it proves.** §12.7's whole argument for storing hands
rather than verdicts is that a review derives what a decision was worth from whatever model is
current -- and that derivation reads a record written weeks earlier against rules that have been
edited since. So the question is never "was this written correctly" but "does it still play", and
`matches` is the only thing that can answer it.

**The faults are checked one at a time, through `_faults`.** `matches` collapses to a bool, so a
test asserting `not matches(...)` passes when any check fires and cannot tell which. That matters
here because the four checks overlap: breaking the deal's alternation also breaks the board chain,
since the scores then rotate one way while the seats rotate the other. Reading the reason is what
makes each test about the thing it is named for.

**The game is built here rather than driven, because the driver does not exist yet.** `a_game`
below is twenty lines of what `game/driver.py` will own -- deal, alternate, carry the board, stop
at a winner -- and it stays in the test when the driver arrives rather than becoming it. That is
the point of the ordering: `matches` is written against the rules, so the driver gets a check it
did not supply itself, and a driver that disagrees with this about how a board carries fails
against something that was not built to agree with it.
"""
import dataclasses
import json

import numpy as np
import pytest

from version_6.src.game.log import (FORMAT, GameRecord, HandRecord, _faults, load, matches,
                                    replay, save)
from version_6.src.rules.hand import Deal, Hand
from version_6.src.rules.seats import SEAT_SLOTS, Player, Seat, seating, slot_of
from version_6.src.rules.size import NARROW, STANDARD

#: a game cannot take more hands than this before the test is the thing that is broken
MOST_HANDS = 64


def play_hand(size, dealing: Player, board: tuple, deck: list):
    """
    One hand dealt off `deck` and laid lowest-legal-first, as a `HandRecord` and its resolution.

    Deterministic on purpose: the lay rule is "the first legal card" so a record built from a seed
    is the same record every run, and a disagreement is about the code rather than about which
    cards happened to come up.
    """
    pone, dealer = tuple(deck[:size.dealt]), tuple(deck[size.dealt:2 * size.dealt])
    thrown = (pone[:size.thrown], dealer[:size.thrown])
    hand = Hand(Deal(pone, dealer), size, board=board)
    for seat in SEAT_SLOTS:
        hand.discard(seat, thrown[slot_of(seat)])
    hand.turn_starter(deck[2 * size.dealt])
    lays = []
    while not hand.play.spent:
        lays.append(hand.play.legal(hand.play.turn)[0])
        hand.lay(lays[-1])
    return HandRecord(dealing=dealing, pone=pone, dealer=dealer, thrown=thrown,
                      starter=deck[2 * size.dealt], lays=tuple(lays), awards=hand.pegs,
                      board=board), hand.resolve()


def a_game(size=STANDARD, seed=0, dealing=Player.FIRST) -> GameRecord:
    """Hands until somebody wins, with the deal alternating and the board carried by person."""
    rng = np.random.default_rng(seed)
    scores = {Player.FIRST: 0, Player.SECOND: 0}
    hands, winner = [], None
    while winner is None:
        assert len(hands) < MOST_HANDS, f'{size.ranks}x{size.suits} seed {seed} never ends'
        roles = seating(dealing)
        board = tuple(scores[roles[seat]] for seat in SEAT_SLOTS)
        one, got = play_hand(size, dealing, board, rng.permutation(size.deck).tolist())
        hands.append(one)
        scores = {roles[Seat.PONE]: got['pone'], roles[Seat.DEALER]: got['dealer']}
        winner = None if got['winner'] is None else roles[got['winner']]
        dealing = dealing.other
    return GameRecord(size=size, hands=tuple(hands), seed=seed, winner=winner)


@pytest.fixture(scope='module')
def games():
    """One game per size, since every test below reads a finished one and none of them write."""
    return {size: a_game(size, seed=at) for at, size in enumerate((STANDARD, NARROW))}


@pytest.mark.parametrize('size', [STANDARD, NARROW])
def test_a_recorded_game_still_produces_the_awards_it_was_written_with(size, games):
    """
    The promise, at the real size and at the one that makes the go dense.

    The go and the reset are the part of the play a record most easily loses, because they are
    awards nobody laid a card for. `STANDARD` reaches them -- 8 gos over the fixture's 11 hands --
    but not in every hand, and a check that fires intermittently is one a change can slip past.
    `NARROW` fires it in all thirteen, on half the deck, which is why both run rather than either.
    """
    record = games[size]
    assert matches(record), _faults(record)
    assert replay(record) == tuple(one.awards for one in record.hands)
    assert record.length == len(record.hands) >= 1


def test_a_record_carries_people_across_hands_and_seats_within_one(games):
    """
    §4.6's distinction as the record holds it: `dealing` is a person, everything else is a seat.

    The deal alternating is what makes the two different, so it is counted rather than asserted of
    one hand -- a record where the same person dealt throughout satisfies every per-hand check and
    is the §13.1 defect in its recorded form.
    """
    record = games[STANDARD]
    dealt = [one.dealing for one in record.hands]
    assert all(isinstance(who, Player) for who in dealt)
    assert all(this is last.other for last, this in zip(dealt, dealt[1:]))
    for one in record.hands:
        assert all(isinstance(seat, Seat) for seat, _, _ in one.awards)
        assert len(one.board) == len(one.thrown) == len(SEAT_SLOTS)
    assert isinstance(record.winner, Player)


def test_a_record_survives_a_file(tmp_path, games):
    """
    Saved and loaded is the same record, and still a replayable one.

    Equality is the strong half -- the dataclasses compare field by field, so a `Seat` that came
    back as the integer `0` or a `Size` rebuilt with a different target fails here. Re-checking
    `matches` afterwards is the half that would catch a round trip that preserved equality of the
    things compared and lost something nothing compares.
    """
    record = games[STANDARD]
    path = save(record, tmp_path / 'deep' / 'one.json')
    assert path.exists(), 'the parent directory is created'
    got = load(path)
    assert got == record
    assert got.size is not record.size and got.size == record.size, 'rebuilt from its fields'
    assert matches(got), _faults(got)


def test_a_file_written_to_another_format_is_refused(tmp_path, games):
    """A shape change bumps `FORMAT`, and an old file then fails to load rather than misreading."""
    path = save(games[NARROW], tmp_path / 'one.json')
    stored = json.loads(path.read_text(encoding='utf-8'))
    stored['format'] = FORMAT + 1
    path.write_text(json.dumps(stored), encoding='utf-8')
    with pytest.raises(ValueError, match='format'):
        load(path)


def changed(record: GameRecord, at: int, **fields) -> GameRecord:
    """`record` with one hand's fields replaced, which is how each fault below is introduced."""
    hands = list(record.hands)
    hands[at] = dataclasses.replace(hands[at], **fields)
    return dataclasses.replace(record, hands=tuple(hands))


def test_an_award_the_rules_no_longer_give_is_caught(games):
    """The re-score, which is what `matches` exists for: the rules changed under a stored hand."""
    record = games[STANDARD]
    seat, points, reason = record.hands[0].awards[0]
    broken = changed(record, 0, awards=((seat, points + 1, reason),) + record.hands[0].awards[1:])
    assert not matches(broken)
    assert any('the rules now award' in one for one in _faults(broken))


def test_a_lay_the_rules_refuse_is_a_fault_rather_than_an_exception(games):
    """
    A record can hold a card nobody could have laid, and the answer to that is `False`.

    Reversing the lays is the cheapest way to produce one that is genuinely unplayable rather than
    merely different -- the second card of the hand is laid first, by a seat that does not hold it.
    `matches` has to survive asking, because the thing it is asked about is a file.
    """
    record = games[STANDARD]
    broken = changed(record, 0, lays=tuple(reversed(record.hands[0].lays)))
    assert not matches(broken)
    assert any('does not play through the rules' in one for one in _faults(broken))


def test_a_board_that_does_not_carry_from_the_last_hand_is_caught(games):
    """
    The chain, which no single hand can check on its own.

    Each hand re-scores perfectly here; what is wrong is between two of them. A driver that reset
    the board, or added a hand's score to the wrong person, writes exactly this.
    """
    record = games[STANDARD]
    broken = changed(record, 1, board=(0, 0))
    assert not matches(broken)
    assert any('the last one left' in one for one in _faults(broken))


def test_a_deal_that_stops_alternating_is_caught(games):
    """§13.1's trap, which is silent everywhere except across the hands it rotates."""
    record = games[STANDARD]
    broken = changed(record, 1, dealing=record.hands[0].dealing)
    assert any('after' in one and 'dealt' in one for one in _faults(broken))


def test_a_game_that_claims_the_wrong_winner_is_caught(games):
    """
    `winner` is stored so the ladder need not replay a game to read it, and checked so that
    storing it is not trusting it.
    """
    record = games[NARROW]
    broken = dataclasses.replace(record, winner=record.winner.other)
    assert not matches(broken)
    assert any('the rules say' in one for one in _faults(broken))


def test_a_game_that_kept_playing_after_it_was_won_is_caught(games):
    """
    §5.3 stops a game the moment the target is crossed, so a record with a hand after that one
    describes hands that were never dealt -- and the board those hands carry is a fiction.
    """
    record = games[STANDARD]
    longer = dataclasses.replace(record, hands=record.hands + (record.hands[-1],))
    assert not matches(longer)
    assert any('had already won' in one for one in _faults(longer))
