"""
The ply-5 model, reduced to the ply-6 one (DESIGN.md §4.1, §8's M8).

**It is a reference implementation now, not the tail.** The window ends at ply five (§4.1a), so
what the head asks for is `jit/sweep.five_matrix`; this is what that kernel is checked against, and
it is checked in turn against `oracle/` at the reduced sizes. Keeping the slow, readable walk is
what makes the fast one believable.

At ply five **four cards remain**, and the first three plies are forced to pone, dealer, pone -- a
seat cannot be stranded while the count is at most `limit - biggest`, and three cards cannot carry
it past thirty. So the dealer lays at ply two whatever happens, the pone can lay at most three of
the first four, and the splits are only `(2, 2)` and `(3, 1)`. The mover never holds four.

**Each choice reduces to a ply-6 problem**, which is where the cost bound comes from: the mover has
at most three distinct ranks, and below each lay three cards remain and `model.ply6` takes over.

**Why this is not one more level of minimax.** Below a ply-5 lay the opponent holds two cards and
has a decision of its own, made without seeing the mover's hand. `ply6.exact_value` assumes full
information and would answer a different game, which is why the ply-6 model guards its entry point
and why this one rolls the line out under each seat's own policy instead.
"""
from dataclasses import dataclass, replace

from version_6.src.model import decision, ply6
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import Size
from version_6.src.state.solver import SolverState


@dataclass(frozen=True, slots=True)
class Context:
    """
    What a live `Play` needs beside it to be projected into a seat's view.

    Carried rather than rebuilt because a rollout projects at every step, and §6.1 allows exactly
    one way to build a player state -- so the rollout must go through `SolverState` each time
    rather than assembling a view beside it.
    """

    kept: tuple
    thrown: tuple = ((), ())
    starter: int | None = None
    board: tuple = (0, 0)

    def seen_by(self, play: Play, seat: Seat):
        return SolverState.of(play, self.kept, self.thrown, self.starter,
                              self.board).project(seat)


def _pegs(awards) -> int:
    return sum(one.points if one.seat is Seat.PONE else -one.points for one in awards)


def rolled(play: Play, context: Context, policy=None, five=None, utility=None,
           needs=None) -> tuple:
    """
    The board the play leaves and what it is worth, each seat laying what its model says.

    **A rollout, not a minimax.** Each seat consults its own view and its own belief, so the line
    that comes out is the one two policies actually produce -- which is what a leaf above needs,
    and is not the same number as what either seat could get against a visible opponent.

    Entered at ply five with `five` given, or at ply six without. That is what makes a **cell**
    cost comparable between the two depths: one lay more, and the same rollout below it.

    **The board advances with the line**, so the seat about to act sees what the lays before it
    paid. That is the same prefix `jit/tail.exact_pair` carries in `runs`: under an affine table
    it cancels out of every comparison and could be left to the end, and under one that bends or
    reads a crossing it decides the choice. `context.board` is where a seat reads it, and the
    walk stops the moment a seat reaches what it needs.

    Returns `(board, value)` -- the pair the play ended on, and `utility` read at it.
    """
    table, want = ply6.reading(play.size, utility, needs)
    run = tuple(context.board)
    over = run[0] >= want[0] or run[1] >= want[1]
    while not play.spent and not over:
        got, over = ply6.absorbed(play.settle(), run, want)
        run = (run[0] + got[0], run[1] + got[1])
        if play.spent or over:
            break
        seat = play.turn
        state = replace(context, board=run).seen_by(play, seat)
        left = len(state.held) + state.opponent_cards
        if left == 4:
            if five is None:
                raise ValueError('four cards remain and no ply-5 policy was given')
            card, _ = five.best(state)
        elif left <= 3:
            if policy is None:
                raise ValueError('a ply-6 policy is required: see decision.Policy')
            card, _ = policy.best(state)
        else:
            raise ValueError(f'{left} cards remain: the rollout starts at ply five or later')
        got, over = ply6.absorbed(play.lay(card), run, want)
        run = (run[0] + got[0], run[1] + got[1])
    return run, float(table[run[0], run[1]])


def value_under_policy(play: Play, context: Context, policy=None, five=None) -> float:
    """
    The pegging differential the rollout leaves, which is `rolled` read under a differential.

    **Not a second path**: the table is `boundary.affine_utility` and the board is taken from
    `context`, so this is what a utility walk comes to when the objective is affine (§4.3). A
    caller with an objective of its own calls `rolled` and reads the value it returns.
    """
    (pone, dealer), _ = rolled(play, context, policy, five)
    return float((pone - dealer) - (context.board[0] - context.board[1]))


def below_for(policy, utility=None, needs=None):
    """
    What follows one lay at ply five: a ply-6 problem, rolled out under `policy`.

    Returned as a closure because `decision.action_values` takes one evaluator and the ply-6 policy
    has to travel with it -- without that cache every branch re-solves ply six, which is the 1,456x
    §4.1's bound is not about.

    **Answers in utility**, read at the board the rollout ends on, because the ply-5 mover's lay is
    chosen on this number and an argmax over points is the wrong argmax under a bending `W`.
    """
    def below(state, card, theirs):
        size = state.size
        left = len(state.held) + state.opponent_cards
        if left != 4:
            raise ValueError(f'{left} cards remain: this is the ply-5 model and it wants four')
        table, want = ply6.reading(size, utility, needs)
        mine, yours = (state.held, theirs) if state.seat is Seat.PONE else (theirs, state.held)
        kept = ((tuple(state.kept), tuple(theirs)) if state.seat is Seat.PONE
                else (tuple(theirs), tuple(state.kept)))
        play = Play.resume(mine, yours, size, laid=state.laid, turn=state.seat,
                           floors=state.floors)
        base = tuple(state.scores)
        laid, done = ply6.absorbed(play.lay(card), base, want)
        here = (base[0] + laid[0], base[1] + laid[1])
        if done:
            return float(table[here[0], here[1]])
        context = Context(kept=kept, starter=state.starter, board=here)
        return rolled(play, context, policy, None, table, want)[1]

    return below
