"""
A seat driven by a person (DESIGN.md §13.1, §13.3).

**A human is a policy.** It answers `discard(state)` and `choose(state)` against a `PlayerState`
exactly as a bot does, so the driver cannot tell the difference and no seat needs special handling
anywhere. That is §13.1 made structural rather than promised: there is no path by which a renderer
could answer a question the rules did not ask.

**What blocks is a callable, and what validates is here.** The terminal reads a line and the
windowed renderer waits on a queue, so *how* the person is asked belongs to the renderer -- but
*whether the answer is legal* does not. version_3 put parsing inside each renderer's own player and
ended with two of them; one of the two is where a rejected discard had to be re-asked and the other
is where it did not. So `ask` supplies an answer and this module decides what an answer means,
which leaves the renderers with no rules in them at all.

`ask(kind, state)` returns whatever the renderer collected: text to be parsed, or cards already
chosen. Both are accepted, because a terminal has a string and a click has a card, and forcing
either through the other's shape is how a display symbol ends up in a computation (§3.1).
"""
from __future__ import annotations

from itertools import combinations

from version_5.src.rules import cards as cardmod


class Rejected(ValueError):
    """An answer that is not a legal move. Carries a sentence a person should read."""


def shown(state) -> tuple:
    """
    The order a hand is displayed and numbered in: **sorted**, everywhere.

    A person reads a sorted hand, and a renderer that sorted only for display would shift every
    position by a card while keeping every move legal -- the person lays something they did not
    pick and nothing downstream reports it. So the sort is not a display choice made per renderer;
    it is the one order both the drawing and the parsing use, and it lives here.

    Sorting by the card integer is rank order with the suits grouped (§3.1), which is what a
    player expects to see.
    """
    return tuple(sorted(int(card) for card in state.held))


def throws_for(state) -> tuple:
    """Every split of this hand, as sorted tuples -- §5.4's fifteen at the standard size."""
    held = tuple(sorted(int(card) for card in state.held))
    return tuple(combinations(held, state.size.thrown))


def parse_cards(answer, state) -> tuple:
    """
    An answer as a tuple of cards this seat actually holds.

    Three shapes are accepted and they are the three a renderer can produce: card symbols
    (`'5H JS'`), one-based positions into the hand (`'1 4'`), and cards already chosen as ints.
    Symbols are tried first, because `'10'` would otherwise be read as two positions.

    **A position indexes `shown(state)`**, the sorted hand, which is the same order a renderer
    draws. One order for both is what keeps a position meaning the card under it.

    Raises `Rejected` rather than returning a best guess -- a misparsed answer that happens to name
    a legal move plays a card the person did not choose, and nothing downstream would report it.
    """
    held = shown(state)
    if isinstance(answer, int):
        answer = (answer,)
    if not isinstance(answer, str):
        got = tuple(int(one) for one in answer)
        for card in got:
            if card not in held:
                raise Rejected(f'{cardmod.render(card, state.size)} is not in your hand')
        return got

    parts = answer.replace(',', ' ').split()
    if not parts:
        raise Rejected('nothing chosen')

    got = []
    for part in parts:
        card = None
        try:
            card = cardmod.parse(part, state.size)
        except ValueError:
            if part.isdigit():
                at = int(part) - 1
                if not 0 <= at < len(held):
                    raise Rejected(
                        f'{part} is not one of the {len(held)} cards you hold') from None
                card = held[at]
        if card is None:
            raise Rejected(f'{part!r} is neither a card nor a position in your hand')
        if card not in held:
            raise Rejected(f'you do not hold {cardmod.render(card, state.size)}')
        if card in got:
            raise Rejected(f'{cardmod.render(card, state.size)} named twice')
        got.append(card)
    return tuple(got)


class Human:
    """
    One person, in one seat.

    `attempts` bounds the re-asking so that a renderer wired to a closed stream fails instead of
    spinning: a terminal at end-of-file otherwise returns the empty string forever, which is a hang
    rather than an error and looks like the solver having stopped.

    `forced` decides what happens when only one card is legal. §5.10 says that is not a decision
    and the *model* is right not to price it -- but a person still has to see the card go down,
    and a card played without them acting reads as the interface having skipped their turn. So a
    renderer asks anyway and the answer is the only card there is; nothing about the review
    changes, because `Reviewing` counts a forced lay as forced whatever the interface did.
    """

    __slots__ = ('ask', 'name', 'attempts', 'forced')

    def __init__(self, ask, name: str = 'you', attempts: int = 100, forced: bool = True):
        self.ask = ask
        self.name = name
        self.attempts = attempts
        self.forced = forced

    def reseed(self, seed):
        """A person is not seeded. Present because every player answers this (§9.2)."""
        return self

    def _insist(self, kind: str, state, read):
        last = None
        for _ in range(self.attempts):
            try:
                return read(self.ask(kind, state, last))
            except Rejected as exc:
                last = str(exc)
        raise Rejected(f'{self.attempts} answers to a {kind} and none of them legal; '
                       f'the last was rejected as: {last}')

    def discard(self, state) -> tuple:
        """§5.3's event 0: `size.thrown` cards to the crib, chosen from what this seat holds."""
        def read(answer):
            got = parse_cards(answer, state)
            if len(got) != state.size.thrown:
                raise Rejected(f'throw exactly {state.size.thrown} cards, not {len(got)}')
            return tuple(sorted(got))

        return self._insist('discard', state, read)

    def choose(self, state) -> int:
        """
        §5.3's event 3: one card, onto the running count.

        A seat with one legal card is not making a decision (§5.10) and is never *priced* as one.
        Whether it is still put to the person is `forced`, and that is an interface question: the
        card has to go down visibly, and a turn that passes without them acting reads as skipped.
        """
        legal = state.legal
        if not legal:
            raise Rejected('no legal card, so this seat should not have been asked')
        if len(legal) == 1 and not self.forced:
            return int(legal[0])

        def read(answer):
            got = parse_cards(answer, state)
            if len(got) != 1:
                raise Rejected(f'lay one card, not {len(got)}')
            if got[0] not in legal:
                raise Rejected(
                    f'{cardmod.render(got[0], state.size)} takes the count past '
                    f'{state.size.limit}')
            return int(got[0])

        return self._insist('play', state, read)

    def __repr__(self) -> str:
        return f'<human {self.name!r}>'
