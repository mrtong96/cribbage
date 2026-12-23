"""
The record of a game, replayable without the policies that made it (DESIGN.md §6.7, §12.7).

**What is stored is hands, not verdicts.** A mistake is a statement about a *policy* -- the gap
between what was played and what the current model would have played -- so freezing one at play time
leaves a catalogue that rots as the model improves. A record holds **what happened**, and a review
derives what it was worth, later, from whatever model is current.

`replay` is what makes that possible: it re-runs the recorded decisions through the rules and checks
they still produce the awards that were recorded, so a record that has drifted from the rules is
caught rather than believed.

**Two orientations, and the record carries both on purpose.** Inside a hand everything is a `Seat`,
because that is what `rules/hand.py` reads: the cards, the board and the awards all arrive in
`SEAT_SLOTS` order. Across hands the only durable thing is a `Player`, because the seats rotate
underneath. So each hand stores who dealt it as a person and everything else as seats, and
`seating` is the one place a score crosses between the two (§4.6). `matches` checks that crossing
in both directions, which is what makes it more than a re-score: a record whose boards do not chain
is a record whose deal rotated one way and whose scores rotated the other.

**Not written atomically, where `store/artifact` is.** An artifact is the output of a run that must
survive being killed halfway; a game is written once, after it has finished, and a lost one is a
seed away from existing again. The layering says the same thing -- `game/` reaches `rules` and
`state` and not `store` (§4.5) -- so the stdlib is the whole dependency here.
"""
import dataclasses
import json
import pathlib
from dataclasses import dataclass

from version_6.src.rules.hand import Deal, Hand
from version_6.src.rules.seats import SEAT_SLOTS, Player, Seat, seating, slot_of
from version_6.src.rules.size import Size
from version_6.src.state.solver import SolverState

#: bumped whenever the stored shape changes, so an old file is refused rather than misread
FORMAT = 1


@dataclass(frozen=True, slots=True)
class HandRecord:
    """
    One hand as it was played: the deal, the throws, the starter, the lays and the awards.

    `dealing` is a **person** and everything else is seat-oriented: `pone` and `dealer` are what
    each seat was dealt, `thrown` and `board` are in `SEAT_SLOTS` order, and `awards` carries the
    `Seat` that earned each one. `board` is the board the hand **started** from, because that is
    what a hand reads; where it ended is something the rules say rather than something stored.
    """

    dealing: Player
    pone: tuple
    dealer: tuple
    thrown: tuple
    starter: int
    lays: tuple
    awards: tuple
    board: tuple


@dataclass(frozen=True, slots=True)
class GameRecord:
    """
    A whole game, as the hands that made it.

    `winner` is stored rather than derived because the ladder asks for it once per game over
    thousands of games and deriving it means replaying one. **Stored is not trusted**: `matches`
    re-derives it from the rules and disagrees if the record was written by something that counted
    the end of a game differently than §5.3 does.
    """

    size: Size
    hands: tuple
    seed: int
    winner: Player

    @property
    def length(self) -> int:
        """How many hands the game took."""
        return len(self.hands)


def _walk(record: GameRecord):
    """
    Every hand re-run through `rules/hand.py`, as `(what was recorded, the hand it produces now)`.

    One walk, two readings: `replay` wants what each hand awarded and `matches` wants that plus
    where each hand left the board. Two walks would be two statements of how a record becomes a
    hand, and they would drift at the first field either one gained.
    """
    for one in record.hands:
        hand = _dealt(record.size, one)
        for card in one.lays:
            hand.lay(card)
        #: a go that ended the game was settled by the driver's `Hand.over`, never by a lay
        hand.over()
        yield one, hand


def _dealt(size: Size, one: HandRecord) -> Hand:
    """One recorded hand up to its opening lead: dealt, both throws taken, the starter cut."""
    hand = Hand(Deal(one.pone, one.dealer), size, board=tuple(one.board))
    for seat in SEAT_SLOTS:
        hand.discard(seat, one.thrown[slot_of(seat)])
    hand.turn_starter(one.starter)
    return hand


@dataclass(frozen=True, slots=True)
class Position:
    """
    One decision a record holds: which hand, who made it, what they saw, and what they chose.

    `seen` is the acting seat's `PlayerState`, projected exactly as the driver projected it when
    the game was played -- so a review prices the position that occurred, not a reconstruction.
    """

    hand: int
    player: Player
    seen: object
    chosen: object


def positions(record: GameRecord):
    """
    Every decision in a record, in the order it was made: both throws, then each lay.

    **The same hand `_walk` builds, stopped at each decision**, so how a record becomes a hand is
    still stated once. Both throws are read off one state before either is taken, because a
    discard is simultaneous (`driver.play_hand` says why), and each lay off the play as it stood.
    """
    for at, one in enumerate(record.hands):
        roles = seating(one.dealing)
        before = SolverState.at_discard(record.size, one.pone, one.dealer, one.board)
        for seat in SEAT_SLOTS:
            yield Position(at, roles[seat], before.project(seat),
                           tuple(one.thrown[slot_of(seat)]))
        hand = _dealt(record.size, one)
        kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)
        for card in one.lays:
            seat = hand.play.turn
            state = SolverState.of(hand.play, kept, one.thrown, one.starter, one.board)
            yield Position(at, roles[seat], state.project(seat), int(card))
            hand.lay(card)


def replay(record: GameRecord) -> tuple:
    """Re-run a record through the rules and return the awards it produces now, hand by hand."""
    return tuple(hand.pegs for _, hand in _walk(record))


def _faults(record: GameRecord) -> list:
    """
    Every way the record and the rules disagree, in the order the hands were played.

    Four checks, and only the first is a re-score. The other three are about the *game*: a deal
    that stopped alternating, a board that did not carry from one hand to the next, and a game that
    ended somewhere other than where it says. A record can be faithful about every card and still
    describe a game nobody could have played, which is the §4.6 failure in its recorded form.

    **A record the rules refuse outright is a fault and not an exception.** `rules/hand.py` raises
    on a card nobody holds or a lay that overruns the count, and a record holding one has failed
    this question rather than been unable to answer it -- so the walk is caught and reported like
    any other disagreement. Nothing is checked past it: everything after an impossible lay is a
    statement about a game that stopped existing there.
    """
    out, scores, dealt_last, ended, at = [], None, None, None, 0
    try:
        for one, hand in _walk(record):
            if hand.pegs != tuple(one.awards):
                out.append(f'hand {at} recorded {one.awards} and the rules now award {hand.pegs}')
            if dealt_last is not None and one.dealing is not dealt_last.other:
                out.append(f'hand {at} was dealt by {one.dealing!r}, after {dealt_last!r} dealt')
            roles = seating(one.dealing)
            if scores is not None:
                want = tuple(scores[roles[seat]] for seat in SEAT_SLOTS)
                if tuple(one.board) != want:
                    out.append(f'hand {at} starts at {tuple(one.board)} '
                               f'and the last one left {want}')
            if ended is not None:
                out.append(f'hand {at} was played after {ended!r} had already won')
            got = hand.resolve()
            scores = {roles[Seat.PONE]: got['pone'], roles[Seat.DEALER]: got['dealer']}
            ended = None if got['winner'] is None else roles[got['winner']]
            dealt_last = one.dealing
            at += 1
    except ValueError as why:
        out.append(f'hand {at} does not play through the rules at all: {why}')
    else:
        if ended is not record.winner:
            out.append(f'the record says {record.winner!r} won and the rules say {ended!r}')
    return out


def matches(record: GameRecord) -> bool:
    """Whether `replay` still reproduces the awards the record was written with."""
    return not _faults(record)


def _stored(record: GameRecord) -> dict:
    """
    The record as plain JSON types. Seats and players go by **name**, never by value.

    A `Seat` has an integer value and a `Player` does not, so a format that stored either by value
    would make one of them unreadable and the other silently interchangeable with a slot. The name
    is the thing that survives a file, and `Player['FIRST']` is how it comes back.
    """
    return {
        'format': FORMAT,
        'size': dataclasses.asdict(record.size),
        'seed': record.seed,
        'winner': record.winner.name,
        'hands': [{'dealing': one.dealing.name,
                   'pone': list(one.pone), 'dealer': list(one.dealer),
                   'thrown': [list(part) for part in one.thrown],
                   'starter': one.starter,
                   'lays': list(one.lays),
                   'awards': [[seat.name, points, reason] for seat, points, reason in one.awards],
                   'board': list(one.board)} for one in record.hands],
    }


def save(record: GameRecord, path) -> pathlib.Path:
    """Write one game. The parent directory is created, because a profile owns its own tree."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_stored(record)), encoding='utf-8')
    return path


def load(path) -> GameRecord:
    """
    Read one game back. `replay` is what checks it still reproduces its own awards.

    The `Size` is rebuilt from its fields rather than looked up by a name, so a record taken at a
    size nobody named still loads -- and `Size.__post_init__` is what vets it, which means a file
    describing an impossible deck fails here rather than at the first hand that reads it.
    """
    got = json.loads(pathlib.Path(path).read_text(encoding='utf-8'))
    if got.get('format') != FORMAT:
        raise ValueError(f'the record is format {got.get("format")}, this reads {FORMAT}')
    hands = tuple(
        HandRecord(dealing=Player[one['dealing']],
                   pone=tuple(one['pone']), dealer=tuple(one['dealer']),
                   thrown=tuple(tuple(part) for part in one['thrown']),
                   starter=one['starter'],
                   lays=tuple(one['lays']),
                   awards=tuple((Seat[name], points, reason)
                                for name, points, reason in one['awards']),
                   board=tuple(one['board']))
        for one in got['hands'])
    return GameRecord(size=Size(**got['size']), hands=hands, seed=got['seed'],
                      winner=Player[got['winner']])
