"""
What a bot is: priced actions, and a rule that serves one of them (DESIGN.md §4.6, §9.1, §12.3).

**Values are primary and the move is derived.** A distribution says what a model would *do* and not
what each alternative was *worth*, and two very different value profiles produce the same
distribution -- so a bot that exposed only its choices could not support a review, and one that
exposed values *beside* an independent choice would have two paths to the same decision. There is
one path: `values` prices, `serve` turns that into a distribution, `choose` draws from it. Nothing
reaches a move except through the serving rule, which is what made version_3's argmax bug
structurally impossible to write here.

**Every bot plays a mixed strategy and a deterministic one is the degenerate case** (§9.1). That is
not a convention to remember: at `SHARP` the serving rule puts all the mass on the best-priced
actions, so a bot with one best action is a point mass and a bot with a tie is a coin flip, and
neither is a different mechanism from a bot that genuinely mixes.

**One orientation, the pone's** (§4.2). `values` answers in the pone's differential whatever seat
is asking, which is what `model/decision.action_values` already answers in -- so a model-backed bot
hands its numbers over unchanged, and the one place a seat's own reading is converted is
`pone_side`. The alternative, values oriented to whoever asked, is how `model/discard.py` ended up
with `value_of` and `value_under` disagreeing about their sign.

**The serving rule is `jit/sampling.py`'s and not a second copy of it.** `softmax_into` is written
to degenerate to the argmax at zero temperature and is shifted by the maximum before exponentiating
so a large score cannot overflow; `draw_at` is the search. Both take the uniform handed in, which
is that module's stated reason for existing: a caller owning its own stream uses the same
implementation rather than rewriting it.

**A bot's stream is its own object.** `rules/deck.py` seeds numba's thread-local generator, and a
bot reaching for that would be sharing the dealer's randomness with its opponent. `reseed` replaces
the stream outright, so a game is replayable from a seed rather than from the history that led to
it -- which is what §9.2's pair needs when it plays the same deck twice.

**Sparsity is the support, and absence is an answer** (§12.6). A bot that is solving prices every
legal action; a bot serving a stored strategy prices the actions its artifact carries. Both satisfy
this interface, because the served distribution is read off whatever was priced -- so an action a
rung never priced is one it never plays, which is a real answer to "would it have done this" and
not a gap. What needs a number outside the support is the *cost* of a deviation, and that is M18's
estimator over this same interface rather than a second accessor beside it.

**Two kinds of number, and the publication says which** (`Mixture`). A rung that prices its actions
publishes values and the temperature reads them; a rung that solved for a *strategy* publishes that
strategy, because a mixture is not a price and no temperature recovers one from the other. The kind
travels with the mapping rather than with the bot, since one bot has both: a model's discard is an
argmax over fifteen priced splits and its play inside the window is the head's own mixture. There is
still one `serve` and one path to a move -- what changed is that the rule is told what it was handed.
"""
import abc

import numpy as np

from version_6.src.jit import sampling
from version_6.src.rules.seats import Seat

#: temperature zero: all the mass on the best-priced actions, which is §9.1's degenerate case
SHARP = 0.0


def pone_side(value: float, seat: Seat) -> float:
    """A number a seat reads as its own gain, restated as the pone's differential (§4.2)."""
    return value if seat is Seat.PONE else -value


class Mixture(dict):
    """
    Published numbers that are **already a distribution**: what a rung does, not what it is worth.

    A solved head holds mixing weights and no per-action value, so there is nothing for a
    temperature to read -- and the obvious substitutes were measured and are not close. Grading
    each candidate the way §4.1b grades a solve, both seats playing it at `CRAMPED` over 4,800
    iterations, as the duality gap:

      * the head's own mixture, **0.097**;
      * the same mixture with every weight below 0.01 trimmed away, 0.503;
      * uniform over the support, which is what pricing it flat and serving at zero comes to,
        **4.963**;
      * its mode alone, 1.853, which is version_3's argmax bug arrived at from the other side.

    **And uniform over the support does not read the solve at all.** An average strategy's support
    is every action regret matching ever tried: it is fixed within the opening iterations and never
    moves -- 30,727 slots, mean 1.689 actions a row, at 300, 1,200 and 4,800 iterations alike -- so
    that rule scores 4.963 at every one of them, to four decimals. A model solved sixteen times as
    long would serve as the same bot, which is the one thing M14 cannot have, since M14 is the
    milestone that rates fidelities against each other.

    So a mixture is served as itself. **The temperature does not reach it**, which is what
    version_5 found at the same seam and recorded for the same reason: the head's average strategy
    already is the distribution the solve produced, and `epsilon` describes that and nothing near
    it. A softer opponent is a rung that solved for a softer mixture, not this one read at a
    different setting.
    """

    def __repr__(self) -> str:
        return f'<Mixture over {len(self)} action(s)>'


class Bot(abc.ABC):
    """
    A served policy. Subclasses price; this serves.

    What a subclass owes is `throws` and `lays` -- the two questions a hand asks -- each returning
    `{action: value}` in the pone's differential. A throw is the cards going to the crib and a lay
    is one card, which is what `game/driver.py` hands straight to `rules/hand.py`.

    **`values` dispatches so that no bot restates how to tell the two apart.** It is the same test
    `state/solver.asked` makes, and having it once means a bot added later cannot get it backwards.

    **The two halves are abstract rather than raising**, so a bot that answers one question and not
    the other fails when it is constructed instead of midway through the hand where it is first
    asked the one it forgot -- §4.5's preference for a rule that cannot be broken over one that is
    noticed. It also keeps the layering linter's stub rule honest, which reads a module as
    unimplemented when it finds `NotImplementedError` in it.
    """

    __slots__ = ('name', 'temperature', '_stream')

    def __init__(self, name: str, seed: int = 0, temperature: float = SHARP):
        self.name = name
        self.temperature = float(temperature)
        self._stream = np.random.default_rng(seed)

    def reseed(self, value: int) -> None:
        """Start the stream again from `value`, so what follows can be replayed."""
        self._stream = np.random.default_rng(value)

    def values(self, state) -> dict:
        """
        What this seat publishes here: values in the pone's differential, or a `Mixture`.

        One method whatever the kind, because a second accessor for the stored case is how the
        estimator for the out-of-support case ends up written twice (§4.6).
        """
        return self.throws(state) if state.starter is None else self.lays(state)

    @abc.abstractmethod
    def throws(self, state) -> dict:
        """What each `(cards to the crib)` is worth. The seat holds its whole deal here."""

    @abc.abstractmethod
    def lays(self, state) -> dict:
        """What each card this seat may lay is worth."""

    def serve(self, published: dict, state) -> dict:
        """
        The serving rule: what a seat published in, the distribution it plays out.

        **One rule told what it was handed**, rather than one rule per kind of rung. Values are
        read at the temperature, and the seat decides which end of them is best because they are
        the pone's; a `Mixture` is a distribution the solve already produced and is normalised and
        played. Both leave by the same return, so `choose` cannot tell them apart and there is no
        second path to a move.

        A mixture arrives seat-oriented already -- it is what this seat plays -- so `pone_side` is
        what the values need and what the weights must not have: negating a strategy would serve
        the dealer the inverse of its own.
        """
        if not published:
            raise ValueError('a seat was asked to act with nothing priced to act with')
        actions = tuple(published)
        if isinstance(published, Mixture):
            weights = np.array([float(published[one]) for one in actions])
            if weights.min() < 0.0 or weights.sum() <= 0.0:
                raise ValueError(f'{weights} is not a distribution over {len(actions)} action(s)')
            return dict(zip(actions, weights / weights.sum()))
        read = np.array([pone_side(float(published[one]), state.seat) for one in actions])
        running = np.zeros(len(actions))
        sampling.softmax_into(read, len(actions), self.temperature, running)
        return dict(zip(actions, np.diff(running, prepend=0.0) / running[-1]))

    def choose(self, state):
        """One action, drawn from the served distribution. The only way a bot reaches a move."""
        served = self.serve(self.values(state), state)
        actions = tuple(served)
        running = np.cumsum([served[one] for one in actions])
        return actions[sampling.draw_at(running, len(actions), float(self._stream.random()))]

    def __repr__(self) -> str:
        how = 'sharp' if self.temperature <= SHARP else f'T={self.temperature:g}'
        return f'<{type(self).__name__} {self.name}, {how}>'
