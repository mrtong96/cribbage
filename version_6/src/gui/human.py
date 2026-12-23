"""
A seat driven by a person (DESIGN.md §4.6b; version_5 §13.1, §13.3).

**A person is a policy.** `Human` answers `choose(state)` against a `PlayerState` exactly as a bot
does -- a throw before the starter, a card after it -- so the driver cannot tell the difference
and no seat needs special handling anywhere. There is no path by which a renderer could answer a
question the rules did not ask.

**What blocks is a callable, and what validates is here.** The terminal reads a line and the window
waits on a queue, so *how* a person is asked belongs to the renderer; *whether an answer is legal*
does not. `ask(kind, state, last)` returns whatever the renderer collected -- text, or cards already
chosen -- and this module decides what it means, with legality read from `PlayerState.legal`, the
rules' own answer, never restated here.

**One order for drawing and for parsing** (`shown`): a typed position means the card drawn there.
A renderer that sorted only its drawing would shift every position by a card while keeping every
move legal -- the person lays something they did not pick and nothing reports it (version_5
§13.10).
"""
from __future__ import annotations

from version_6.src.game import view


class Rejected(ValueError):
    """An answer that is not a legal move, carrying a sentence a person should read."""


def shown(state) -> tuple:
    """The order a hand is drawn and numbered in: sorted, everywhere."""
    return tuple(sorted(int(card) for card in state.held))


def parse_cards(answer, state) -> tuple:
    """
    An answer as cards this seat holds: card names (`'5H JS'`), one-based positions into
    `shown(state)` (`'1 4'`), or cards already chosen as ints. Names are tried first, so `'10'`
    is never read as two positions. Raises `Rejected` rather than guessing.
    """
    held, size = shown(state), state.size
    if isinstance(answer, int):
        answer = (answer,)
    if not isinstance(answer, str):
        got = tuple(int(one) for one in answer)
        for card in got:
            if card not in held:
                raise Rejected(f'{view.name_of(card, size)} is not in your hand')
        return got
    parts = answer.replace(',', ' ').split()
    if not parts:
        raise Rejected('nothing chosen')
    #: `23` with no space is positions 2 and 3: no card is named by digits alone and no hand is
    #: that long, so a run of digits past the hand's length can only mean one position per digit
    parts = [one for part in parts for one in
             (list(part) if part.isdigit() and len(part) > 1 and int(part) > len(held)
              else [part])]
    got = []
    for part in parts:
        try:
            card = view.read(part.upper(), size)
        except ValueError:
            if not part.isdigit():
                raise Rejected(f'{part!r} is neither a card nor a position in your hand') from None
            at = int(part) - 1
            if not 0 <= at < len(held):
                raise Rejected(f'{part} is not one of the {len(held)} cards you hold') from None
            card = held[at]
        if card not in held:
            raise Rejected(f'you do not hold {view.name_of(card, size)}')
        if card in got:
            raise Rejected(f'{view.name_of(card, size)} named twice')
        got.append(card)
    return tuple(got)


class Human:
    """
    One person in one seat. `ask(kind, state, last)` collects an answer; `last` is why the
    previous one was refused, or `None`.

    `attempts` bounds the re-asking, so a renderer wired to a closed stream fails rather than
    spinning on empty answers. **A forced lay is still asked**: one legal card is not a decision
    and is never priced as one, but a turn that passes without the person acting reads as the
    interface having skipped them (version_5 §13.10).
    """

    __slots__ = ('ask', 'name', 'attempts')

    def __init__(self, ask, name: str = 'you', attempts: int = 100):
        self.ask, self.name, self.attempts = ask, name, attempts

    def reseed(self, value: int) -> None:
        """A person is not seeded. Present because every seat answers it."""

    def _insist(self, kind: str, state, read):
        last = None
        for _ in range(self.attempts):
            try:
                return read(self.ask(kind, state, last))
            except Rejected as why:
                last = str(why)
        raise Rejected(f'{self.attempts} answers to a {kind} and none of them legal; '
                       f'the last was refused as: {last}')

    def choose(self, state):
        return self._throw(state) if state.starter is None else self._lay(state)

    def _throw(self, state) -> tuple:
        want = state.size.thrown

        def read(answer):
            got = parse_cards(answer, state)
            if len(got) != want:
                raise Rejected(f'throw exactly {want} cards, not {len(got)}')
            return tuple(sorted(got))
        return self._insist('discard', state, read)

    def _lay(self, state) -> int:
        legal = state.legal()
        if not legal:
            raise Rejected('no legal card, so this seat should not have been asked')

        def read(answer):
            got = parse_cards(answer, state)
            if len(got) != 1:
                raise Rejected(f'lay one card, not {len(got)}')
            if got[0] not in legal:
                raise Rejected(f'{view.name_of(got[0], state.size)} takes the count past '
                               f'{state.size.limit}')
            return int(got[0])
        return self._insist('lay', state, read)

    def __repr__(self) -> str:
        return f'<human {self.name!r}>'
