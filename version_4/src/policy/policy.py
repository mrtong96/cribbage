"""
A policy: what each option is worth, and the rule that turns that into a choice
(DESIGN.md §7.2, §11.1, §13.3, §4.5).

Cribbage asks a player exactly **two questions**, and a policy answers both:

  * the **discard** — which two of six to throw to the crib (§3.1), fifteen options;
  * the **play** — which card to lay next (§3.2), at most four options.

Those are *decisions*, not quantities. Each carries its own values and its own serving rule,
because the two live on different scales and nothing says one temperature suits both.

**What the values mean is declared, not implied.** §4.5 requires every claim to name its unit, and
a policy's values are a claim: a heuristic score, an expected point differential, and a win
probability are three different things that would otherwise all arrive as "values". Declaring the
unit matters most for the serving rule — **temperature is in the units of the values** (§11.1), so
`T = 1` against points and `T = 1` against probabilities are entirely different policies. A model
that changes unit and keeps its temperature has silently changed strategy.

**Values are exposed; only the decision methods return a choice.** §13.3 needs the values, since a
review has to say what each alternative was worth and a distribution cannot answer that — two
different value profiles produce the same probabilities. Exposing them must not reintroduce v3's
argmax bug, so the accessors return numbers and the decision methods return cards. Nothing reaches
a move except through the serving rule (§11.1).

**The distribution is derived, never stored.** One source of truth: change the temperature and
every consumer sees it, because there is nothing else to update.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from version_4.src.policy.serving import Greedy, Serving
from version_4.src.rules.cards import Card
from version_4.src.rules.pegging import PlayState
from version_4.src.rules.seats import Seat

#: a throw is the pair of cards sent to the crib; a lay is the single card put on the pile
Throw = tuple[Card, ...]

#: Per-hand scratch a policy may carry between its own two decisions.
#:
#: A trained pegging key is conditioned on whether the *kept* four cards were a flush (§9.1), and
#: that is fixed when the discard is made — by the third lay the remaining cards no longer answer
#: it. The raters are plain functions shared between every bot playing a policy, so the state
#: cannot live on the policy; it lives on the `Bot`, which is per-player, and is handed to the
#: raters explicitly. A policy with nothing to remember simply ignores it.
Memory = dict

#: scores every throw available from a six-card hand
RateThrows = Callable[[Seat, tuple[Card, ...], list[Throw], Memory], np.ndarray]

#: scores every card legally layable from the current play state
RateLays = Callable[[Seat, PlayState, list[Card], Memory], np.ndarray]


class Unit(enum.Enum):
    """
    What a policy's numbers are denominated in (§4.5).

    Not decoration. Temperature divides the values (§11.1), so the same temperature means
    different things in each of these, and a value function that changes unit without changing
    its serving rule has changed how it plays without anyone saying so.
    """

    #: an arbitrary scale with no interpretation beyond its own ordering
    HEURISTIC = 'heuristic'
    #: expected point differential, the EV model's currency (§5.1)
    POINTS = 'points'
    #: probability of winning the game — the objective itself (§5.1)
    WIN = 'win probability'


@runtime_checkable
class Valued(Protocol):
    """Anything a review can ask "what was each option worth?" of (§13.3)."""

    unit: Unit

    def discard_values(self, seat: Seat, six: tuple[Card, ...]) -> dict[Throw, float]: ...

    def play_values(self, seat: Seat, state: PlayState) -> dict[Card, float]: ...


@dataclass(slots=True)
class Policy:
    """
    A named policy over both of cribbage's decisions.

    `rate_throws` and `rate_lays` supply the numbers; `discard_serving` and `play_serving` turn
    them into probabilities. The two serving rules are separate on purpose — see the module note.
    """

    name: str
    unit: Unit
    rate_throws: RateThrows
    rate_lays: RateLays
    discard_serving: Serving = field(default_factory=Greedy)
    play_serving: Serving = field(default_factory=Greedy)

    # --- what a review reads (§13.3): numbers, never a choice ---------------------------

    def discard_values(self, seat: Seat, six: tuple[Card, ...],
                       memory: Memory = None) -> dict[Throw, float]:
        """Every throw available from these six cards, and what each is worth."""
        options = self.throws(six)
        values = np.asarray(self.rate_throws(seat, six, options, memory if memory is not None
                                             else {}), dtype=float)
        return dict(zip(options, values.tolist()))

    def play_values(self, seat: Seat, state: PlayState,
                    memory: Memory = None) -> dict[Card, float]:
        """Every card legally layable here, and what each is worth."""
        legal = list(state.legal_plays(seat))
        values = np.asarray(self.rate_lays(seat, state, legal, memory if memory is not None
                                           else {}), dtype=float)
        return dict(zip(legal, values.tolist()))

    # --- what the game asks (§11.1): a choice, always sampled ---------------------------

    @staticmethod
    def throws(six: tuple[Card, ...]) -> list[Throw]:
        """The fifteen ways to throw two of six (§3.1)."""
        return [tuple(pair) for pair in combinations(six, 2)]

    def discard(self, seat: Seat, six: tuple[Card, ...],
                rng: np.random.Generator, memory: Memory = None) -> Throw:
        memory = {} if memory is None else memory
        options = self.throws(six)
        values = np.asarray(self.rate_throws(seat, six, options, memory), dtype=float)
        return options[int(rng.choice(len(options),
                                      p=self.discard_serving.distribution(values)))]

    def play(self, seat: Seat, state: PlayState, rng: np.random.Generator,
             memory: Memory = None) -> Card:
        legal = list(state.legal_plays(seat))
        if len(legal) == 1:
            return legal[0]
        values = np.asarray(self.rate_lays(seat, state, legal,
                                           {} if memory is None else memory), dtype=float)
        return legal[int(rng.choice(len(legal), p=self.play_serving.distribution(values)))]


@dataclass(slots=True)
class Bot:
    """
    A `Policy` bound to a generator, satisfying `game.player.Player`.

    The generator lives here rather than in the policy so the same policy can appear twice on a
    ladder with independent randomness — which §11.2.1 requires, since sharing a stream across a
    pair stops meaning anything at the first divergence.
    """

    policy: Policy
    rng: np.random.Generator
    #: per-hand scratch, cleared at each discard — see `Memory`
    memory: Memory = field(default_factory=dict)
    #: the board as this hand begins, per seat, for a policy that prices against `W` (§8.1.2)
    board: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.policy.name

    def observe(self, seat: Seat, mine: int, theirs: int) -> None:
        """
        `game.player.Observer`: the driver tells this bot the score before the hand.

        Kept on the **bot** rather than the policy because one `Policy` is shared by every bot
        that plays it — two sides of a pair, and every game in a series. State on the policy would
        be a race between them; the bot is the thing there is one of per seat per game.
        """
        self.board[seat] = (mine, theirs)

    def discard(self, seat: Seat, six: tuple[Card, ...]) -> Throw:
        self.memory.clear()
        if seat in self.board:
            self.memory['board'] = self.board[seat]
        chosen = self.policy.discard(seat, six, self.rng, self.memory)
        self.memory['keep'] = tuple(card for card in six if card not in chosen)
        return chosen

    def play(self, seat: Seat, state: PlayState) -> Card:
        return self.policy.play(seat, state, self.rng, self.memory)


def bot(policy: Policy, seed: int) -> Bot:
    """A seeded bot, so a game replays and a pair reproduces (§7.3.4)."""
    return Bot(policy, np.random.default_rng(seed))
