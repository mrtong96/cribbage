"""
The discard, priced in both units by two rungs (DESIGN.md §4.6b item 3; version_5 §12.2).

**Points are the EV model's and `W` is the board model's, and nothing here prices anything.** Both
come out of `Solved.throws` -- the same method that serves each rung's own discard -- so what a
review says a split is worth and what that rung would have played cannot come apart. A review is
the two price lists read side by side: each unit's costs from its own best, the chosen split's
cost in each, and the bar from the board model's own `epsilon`.

**Exact, because a discard is enumerated.** Fifteen splits at `STANDARD`, each priced by
walking the model's own tables; nothing is sampled, so the only uncertainty gate is the model's
exploitability. That is the board model's `epsilon` for the seat choosing (§4.3r), in win
probability, which is the unit it optimised.

**Outside the band there is no `W` column.** Pricing a discard under `W` needs the play's spread of
boards, which a board model carries and the EV model's artifact does not -- so the EV model's split
cannot be put in win probability at a board no walk reached. The review there is in points,
labelled `fallback`, and its bar is zero until the EV model has a recorded `epsilon` of its own.
Recording the EV model's spread once would lift that, and is noted in §4.6b as a later step.

**The play is sampled** (§4.6b item 4, `trainer/rollout.py`): each rung prices its own unit by
playing the hand out under its own belief and policy, points by the EV model and `W` by the board
model, over the same worlds. A lay the belief cannot describe is declined and returns `None`, which
`Reviewing` counts as unpriced rather than pretending to have reviewed it.
"""
import math

from version_6.src.bot.serving import pone_side
from version_6.src.rules.seats import slot_of
from version_6.src.trainer import rollout
from version_6.src.trainer.review import (POINTS, WIN, Cost, Doubt, Review, costs_of, key,
                                          ranked)


class Advisor:
    """Prices a seat's decision against a `bot.field.Paged` field, in both units."""

    def __init__(self, field, worlds: int = rollout.WORLDS, seed: int = 0,
                 recheck: int = rollout.RECHECK):
        self.field, self.worlds, self.seed, self.recheck = field, worlds, seed, recheck

    def review(self, state, chosen):
        """A `Review` of `chosen` at `state`, or `None` where it cannot be priced."""
        if state.starter is None:
            return self.discard(state, chosen)
        try:
            return self.lay(state, chosen)
        except rollout.Inconsistent:
            return None

    def _epsilon(self, standing, seat) -> float:
        if standing.solved and standing.epsilon is not None:
            return float(standing.epsilon[slot_of(seat)])
        return 0.0

    def lay(self, state, chosen) -> Review:
        """
        A lay, priced by rollout in each rung's unit over the same worlds and streams, each from
        the card that rung would most often lay (`rollout.preferred`), and signed: the answering
        rung's card is the review's `reference`, whatever card the worlds happened to favour.

        **The seed is the position's**, so pricing one decision twice gives one answer and two
        decisions do not share their worlds by accident.
        """
        board = tuple(state.scores)
        standing = self.field.standing(board)
        seed = self.seed + (hash((tuple(state.gone), tuple(state.held), board)) & 0x7FFFFFFF)
        blind = self.field.blind
        sampled = rollout.values(state, blind, self.worlds, seed, opponent=self.field)
        mine, points = rollout.costs(sampled, rollout.preferred(blind, state, sampled, chosen))
        win, rung, table = None, blind, None
        if standing.solved:
            rung, table = self.field.mounted(board), self.field.table
            sampled = rollout.values(state, rung, self.worlds, seed, table=table,
                                     opponent=self.field)
            mine, win = rollout.costs(sampled, rollout.preferred(rung, state, sampled, chosen))
        unit = WIN if win is not None else POINTS
        gate = win if win is not None else points
        chosen = int(chosen)
        again = None
        if self.recheck and chosen != mine and gate[chosen][0] < 0.0:
            #: **fresh worlds, not more of the same**: the first pricing is why this lay is being
            #: looked at again, so its luck must not be in the number that decides it
            fresh = rollout.values(state, rung, self.recheck, seed ^ 0x2545F491, table=table,
                                   cards=(mine, chosen), opponent=self.field)
            again = rollout.costs(fresh, mine)[1][chosen]
            gate = dict(gate)
            gate[chosen] = again
            if win is None:
                points = gate
            else:
                win = gate
        got = tuple(Cost(card, win[card][0] if win is not None else math.nan, points[card][0],
                         gate[card][1]) for card in points)
        #: how well trained the answering head is along this hand: both seats' reach only falls,
        #: and the tail adds no factor, so a hand once unsettled stays so through its last lay
        reach = rung.line(state)
        return Review('lay', board, state.seat, chosen, ranked(got, unit), unit,
                      Doubt.SAMPLED if standing.solved else Doubt.FALLBACK,
                      self._epsilon(standing, state.seat), standing, state, reference=mine,
                      recheck=None if again is None else (*again, self.recheck),
                      reach=reach)

    def posterior(self, review, top: int = 8):
        """
        What the answering model believed the opponent held at a reviewed lay (`rollout.Posterior`):
        the belief its worlds were drawn from, so a person can see why the cards were priced as
        they were. `None` for a discard, where the opponent's cards are still six and unseen.
        """
        state = review.snapshot
        if review.kind != 'lay' or state is None:
            return None
        board = tuple(state.scores)
        rung = (self.field.mounted(board) if self.field.standing(board).solved
                else self.field.blind)
        return rollout.posterior(state, rung, opponent=self.field, top=top)

    def prices(self, state) -> tuple:
        """
        `(points, win, standing)` for every split, each oriented to the seat choosing and keyed by
        `review.key`. `win` is `None` where no board model was solved at this board.
        """
        board = tuple(state.scores)
        standing = self.field.standing(board)
        points = _oriented(self.field.blind.throws(state), state.seat)
        win = (_oriented(self.field.mounted(board).throws(state), state.seat)
               if standing.solved else None)
        return points, win, standing

    def discard(self, state, chosen) -> Review:
        points, win, standing = self.prices(state)
        if win is not None and set(win) != set(points):
            raise ValueError(f'the two rungs priced different splits: {sorted(set(win) ^ set(points))}'
                             ' -- one of them was not dealt the cards the other was')
        unit = WIN if win is not None else POINTS
        epsilon = self._epsilon(standing, state.seat)
        return Review('discard', tuple(state.scores), state.seat, key(chosen),
                      ranked(costs_of(points, win), unit), unit,
                      Doubt.NONE if standing.solved else Doubt.FALLBACK, epsilon, standing,
                      state)


def _oriented(published: dict, seat) -> dict:
    """A rung's throws, pone-side as every bot publishes them, read from the choosing seat."""
    return {key(throw): pone_side(float(value), seat) for throw, value in published.items()}
