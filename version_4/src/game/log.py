"""
Replaying a recorded game (DESIGN.md §7.3.4, §7.5).

§7.5 puts the log format on the must-rebuild list because §13's trainer reviews hands from it and
every reproducibility claim in §7.3 rests on it. What makes it worth having is a property stronger
than "we saved the result":

> a recorded game re-derives **without the players that produced it**.

That is §7.3.4's distinction between *re-derivable* and *re-runnable*, made concrete. A log that
needed the original policies back would be a cache of one session; one that replays from the cards
and the decisions alone is an artifact, and it stays readable after the models that made those
decisions have been retrained away.

Replay is therefore also a **test of the rules engine**: feed the recorded decisions back through
`play_hand` and the awards must come out identical, award for award and in the same order. Any
divergence is a rules change, which §3.7 says makes every number measured under the old build
incomparable rather than merely dated.
"""
from __future__ import annotations

from dataclasses import dataclass

from version_4.src.game.driver import GameRecord, HandRecord, _seating
from version_4.src.game.player import Scripted
from version_4.src.rules.hand import TARGET, play_hand
from version_4.src.rules.seats import Player as Person


class ReplayMismatch(AssertionError):
    """
    A recorded hand did not reproduce.

    Raised loudly and with the divergence quoted, because the plausible causes are a changed rules
    engine or a log that lost information, and both are serious: the first invalidates comparisons
    (§3.7), the second means the artifact was never re-derivable in the first place.
    """


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """What a replay produced, so a caller can compare rather than only assert."""

    hands: tuple[HandRecord, ...]
    scores: dict[Person, int]
    winner: Person | None


def replay_hand(record: HandRecord, scores: dict[Person, int], target: int = TARGET):
    """
    Re-derive one hand from its record alone.

    The players are `Scripted` (§11.1) — they hold the recorded decisions and nothing else — so
    nothing about the original policies is consulted or needed.
    """
    seats = _seating(record.dealer)
    scripted = Scripted(record.throws, list(record.plays))
    before = {seat: scores[person] for seat, person in seats.items()}

    result = play_hand(
        record.deal,
        lambda seat, six: scripted.discard(seat, six),
        lambda seat, state: scripted.play(seat, state),
        scores=before,
        target=target,
    )
    after = {person: result.scores[seat] for seat, person in seats.items()}
    return result, after


def replay(record: GameRecord, target: int = TARGET) -> ReplayResult:
    """
    Re-derive a whole game and check it against what was recorded.

    Raises `ReplayMismatch` on the first hand that diverges, naming the hand and the two award
    sequences. Returns the re-derived record on success, so callers can compare further if they
    want to rather than trusting an assertion.
    """
    scores = {person: 0 for person in Person}
    rebuilt: list[HandRecord] = []

    for index, hand_record in enumerate(record.hands):
        result, after = replay_hand(hand_record, scores, target=target)

        if result.awards != hand_record.awards:
            raise ReplayMismatch(
                f'hand {index} did not reproduce.\n'
                f'  recorded: {list(hand_record.awards)}\n'
                f'  replayed: {list(result.awards)}'
            )
        if after != hand_record.scores_after:
            raise ReplayMismatch(
                f'hand {index} reproduced its awards but not its scores: '
                f'recorded {hand_record.scores_after}, replayed {after}'
            )

        rebuilt.append(
            HandRecord(
                dealer=hand_record.dealer,
                deal=hand_record.deal,
                throws=hand_record.throws,
                plays=hand_record.plays,
                awards=result.awards,
                scores_after=after,
            )
        )
        scores = after

    winner = next((p for p, s in scores.items() if s >= target), None)
    if winner != record.winner:
        raise ReplayMismatch(f'replayed winner {winner} != recorded {record.winner}')
    return ReplayResult(tuple(rebuilt), scores, winner)


def hands_in(record: GameRecord):
    """
    Every hand as `(hand_index, seat_of, HandRecord)`, for review and for the trainer (§13).

    Yields the seating alongside the record because a reviewer asking "what did *I* score" needs
    the person-to-seat mapping for that hand, and reconstructing it at each call site is how the
    two axes get confused again.
    """
    for index, hand_record in enumerate(record.hands):
        yield index, _seating(hand_record.dealer), hand_record
