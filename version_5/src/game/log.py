"""
The record of a game, replayable without the policies that made it (DESIGN.md §6.7, §12.7).

**What is stored is hands, not verdicts** (§13.7). A mistake is a statement about a *policy* -- the
gap between what was played and what the current model would have played -- so freezing one at play
time leaves a catalogue that rots as the model improves. That matters more here than it did in
version_3, because version_5's model changes underneath the user continuously as the sweep advances:
a board reviewed today from the fallback may be reviewed next month from a solved policy.

So a record holds **what happened**, and a review derives what it was worth, later, from whatever
model is current. `replay` is what makes that possible: it re-runs the recorded decisions through the
rules and reproduces the awards, with no policy in sight.

**Provenance travels with it** (§6.7): the size the game was played at, the seed, who dealt first and
what the board opened at. A log that cannot say which rules produced it is a record of an argument
nobody can re-run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from version_5.src.rules import hand as hands
from version_5.src.rules.play import Award
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.rules.size import Size


@dataclass(frozen=True, slots=True)
class HandRecord:
    """
    One hand: the cards, the decisions, and the awards in the order they happened.

    `laid` is the cards in the order they were played, which is what lets the play be re-run without
    the policy -- and `awards` is §5.3's sequence, which is what lets a crossing be located rather
    than inferred from the totals.
    """

    dealer: Player
    deal: hands.Deal
    thrown: dict[Seat, tuple[int, ...]]
    laid: tuple[int, ...]
    awards: tuple[Award, ...]
    scores_after: dict[Player, int]


@dataclass(frozen=True, slots=True)
class GameRecord:
    """A finished game, and enough provenance to re-derive it."""

    hands: tuple[HandRecord, ...]
    scores: dict[Player, int]
    winner: Player | None
    first_dealer: Player
    opening: dict[Player, int]
    size: Size
    seed: int | None = None
    #: free-form, for whatever produced this -- rung names, model versions (§6.7)
    players: dict[Player, str] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.hands)

    def __repr__(self) -> str:
        who = self.winner.name if self.winner else 'nobody'
        return (f'<game of {self.length} hands, {who} won, '
                f'{self.scores[Player.FIRST]}-{self.scores[Player.SECOND]}>')


def replay(record: GameRecord) -> GameRecord:
    """
    Re-run a recorded game from its decisions, and return what that produced.

    **No policy is consulted.** The throws and the lay order are read from the record, so what this
    checks is that the *rules* reproduce the awards -- which is the property §12.7 needs for a review
    to be re-derivable, and the property M3 is accepted on.

    A mismatch between this and the original is a rules change, a log that lost something, or a
    driver that did something the record does not show. All three are worth failing loudly for.
    """
    size = record.size
    running = dict(record.opening)
    out: list[HandRecord] = []
    winner = None

    for original in record.hands:
        seats = seating(original.dealer)
        board = {seat: running[seats[seat]] for seat in SEAT_SLOTS}
        order = list(original.laid)

        def discard(state, _thrown=original.thrown):
            return _thrown[state.seat]

        def choose(state, _order=order):
            """The next recorded card, which by construction is legal for whoever is to act."""
            return _order.pop(0)

        played = hands.play(original.deal, board, size, discard, choose)
        for seat in SEAT_SLOTS:
            running[seats[seat]] = played.scores[seat]
        out.append(HandRecord(original.dealer, original.deal, original.thrown,
                              original.laid, played.awards, dict(running)))
        if played.winner is not None:
            winner = seats[played.winner]
            break

    return GameRecord(tuple(out), running, winner, record.first_dealer, record.opening,
                      size, record.seed, record.players)


def matches(first: GameRecord, second: GameRecord) -> bool:
    """
    Whether two records are the same game, award for award.

    Compares the *sequences* rather than the totals, because §5.6 turns on order: two games with
    identical final scores can differ in who crossed first, and that is the difference the endgame
    is about.
    """
    if first.length != second.length or first.winner is not second.winner:
        return False
    if first.scores != second.scores:
        return False
    return all(a.awards == b.awards and a.laid == b.laid and a.deal == b.deal
               for a, b in zip(first.hands, second.hands))


# --- on disk ------------------------------------------------------------------------------------
#
# **JSON, and a whole game to a file.** version_3 stored a corpus of 100k games and reached for a
# packed numpy part file; a profile (§13.7) writes one game at a time and reads it back months
# later, so the format that matters here is the one a person can open and a later reader can still
# parse. A game is about nine hands, so the size argument does not arise.
#
# Everything §6.7 needs to re-derive the game travels with it -- the size, the seed, who dealt
# first, what the board opened at -- because a log that cannot say which rules produced it is a
# record of an argument nobody can re-run.

import json
import pathlib

from version_5.src.rules.size import Size as _Size

#: bumped when the shape changes in a way an old reader would misread rather than reject
FORMAT = 1


def _size_to(size: Size) -> dict:
    return {'ranks': size.ranks, 'suits': size.suits, 'dealt': size.dealt, 'kept': size.kept,
            'target': size.target, 'fifteen': size.fifteen, 'limit': size.limit,
            'court': size.court, 'jack': size.jack}


def to_dict(record: GameRecord) -> dict:
    """A game as plain data. Enums go out as their values, which are already words."""
    return {
        'format': FORMAT,
        'size': _size_to(record.size),
        'seed': record.seed,
        'first_dealer': record.first_dealer.value,
        'opening': {who.value: int(score) for who, score in record.opening.items()},
        'scores': {who.value: int(score) for who, score in record.scores.items()},
        'winner': None if record.winner is None else record.winner.value,
        'players': {who.value: name for who, name in record.players.items()},
        'hands': [
            {
                'dealer': one.dealer.value,
                'deal': {'pone': list(one.deal.pone), 'dealer': list(one.deal.dealer),
                         'starter': one.deal.starter},
                'thrown': {seat.value: list(cards) for seat, cards in one.thrown.items()},
                'laid': list(one.laid),
                'awards': [[a.seat.value, int(a.points), a.reason] for a in one.awards],
                'scores_after': {who.value: int(s) for who, s in one.scores_after.items()},
            }
            for one in record.hands
        ],
    }


def from_dict(got: dict) -> GameRecord:
    """
    The inverse of `to_dict`, refusing a format it would misread.

    **Refusing rather than best-effort**: a reader that silently accepted a newer shape would
    return a game missing whatever the new shape added, and every review derived from it would be
    of a hand that was not played (§6.7).
    """
    if got.get('format') != FORMAT:
        raise ValueError(f'this reader is log format {FORMAT} and that file is '
                         f'{got.get("format")!r}; it would be read wrongly rather than rejected')
    size = _Size(**got['size'])
    hands_out = []
    for one in got['hands']:
        deal = hands.Deal(tuple(one['deal']['pone']), tuple(one['deal']['dealer']),
                          one['deal']['starter'])
        hands_out.append(HandRecord(
            Player(one['dealer']), deal,
            {Seat(k): tuple(v) for k, v in one['thrown'].items()},
            tuple(one['laid']),
            tuple(Award(Seat(a), int(p), r) for a, p, r in one['awards']),
            {Player(k): int(v) for k, v in one['scores_after'].items()}))
    return GameRecord(
        tuple(hands_out),
        {Player(k): int(v) for k, v in got['scores'].items()},
        None if got['winner'] is None else Player(got['winner']),
        Player(got['first_dealer']),
        {Player(k): int(v) for k, v in got['opening'].items()},
        size, got['seed'],
        {Player(k): v for k, v in got.get('players', {}).items()})


def save(record: GameRecord, path) -> pathlib.Path:
    """Write one game. The parent directory is created, because a profile owns its own tree."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(record), indent=1, sort_keys=True))
    return path


def load(path) -> GameRecord:
    """Read one game back. `replay` is what checks it still reproduces its own awards."""
    return from_dict(json.loads(pathlib.Path(path).read_text()))
