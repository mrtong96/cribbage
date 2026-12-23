"""
The two bots that exist before a model does (DESIGN.md §4.6, §9.7).

§9.7's minimum field, and the whole of it: **uniform play, which anchors zero, and one simple
heuristic, which catches a bot that is broken rather than merely weak.** version_5's eighteen-rung
crossed field answered *what skill is worth what* and that question is answered -- a finding is
read rather than re-run -- so what M13 needs from a field is bots of **known relative strength**,
which is a much smaller ask than bots that are strong.

**Neither is a model and neither pretends to be.** `Greedy` keeps the hand that counts most on its
own and pegs whatever is available this instant. It throws to its own crib as readily as to the
opponent's, because it has no crib model to know the difference, and it never looks a lay ahead.
That is deliberate: a heuristic that needed tuning would be a thing to get wrong, and what the
ladder needs here is a rung whose ordering against uniform play is not in question.

**Both price in the pone's differential**, through `pone_side`, because both naturally compute what
is good for whoever is asking. That conversion is the one place a seat's own reading enters, and
`serving.Bot` is what applies the seat again when it serves.

**Each answers to a default name**, because a rung is named by what it is and a rating table
accumulated over weeks cannot afford two bots under one name. `ladder/rate.ANCHOR` is `Uniform`'s,
which is what makes zero on that table mean "plays at random" rather than "whoever was weakest".
"""
import numpy as np

from version_6.src.bot.serving import Bot, pone_side
from version_6.src.model.discard import splits
from version_6.src.rules import show


class Uniform(Bot):
    """
    Everything legal, priced alike.

    The anchor: a rating scale needs a rung whose strength is a definition rather than a
    measurement, and "plays at random" is the only one of those. It prices rather than declining
    to -- every action at zero is a real statement, and it is what makes the served distribution
    uniform without `serve` needing a special case for a bot that has no opinion.
    """

    __slots__ = ()

    def __init__(self, name: str = 'uniform', **rest):
        super().__init__(name, **rest)

    def throws(self, state) -> dict:
        return {throw: 0.0 for _, throw in splits(state.kept, state.size)}

    def lays(self, state) -> dict:
        return {card: 0.0 for card in state.legal()}


class Greedy(Bot):
    """
    Keeps what counts most at the show, and lays whatever pegs most now.

    **The keep is averaged over the starters this seat cannot account for**, which is the honest
    reading of what a hand is worth before the cut: `rules/show.against_every_starter` scores the
    keep against each one in a single call, and `state.unseen()` is the pool the seat may average
    over without knowing anything it should not. What is left out is the crib -- both halves of it
    -- so this bot hands its own dealer good cards and concedes nothing to its own.

    **The lay is this instant only.** `would_award` is the same primitive `jit/play.lay` scores
    with, including the go where the floors prove one and excluding it where they do not, so a
    greedy bot and the hand it is playing cannot disagree about what a card just earned.
    """

    __slots__ = ()

    def __init__(self, name: str = 'greedy', **rest):
        super().__init__(name, **rest)

    def throws(self, state) -> dict:
        room = list(state.unseen())
        out = {}
        for keep, throw in splits(state.kept, state.size):
            got = show.against_every_starter(keep, state.size)
            out[throw] = pone_side(float(np.mean(got[room])), state.seat)
        return out

    def lays(self, state) -> dict:
        return {card: pone_side(float(state.would_award(card)[0]), state.seat)
                for card in state.legal()}
