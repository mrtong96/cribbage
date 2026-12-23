"""
The ply-6 model, solved explicitly (DESIGN.md §4.1, §7.1).

With four-card keeps the tail is lays five to eight, so at ply six **three cards remain** and the
subgame is small enough to compute rather than sample. §4.1's case analysis, by what the seat to
move holds:

| it holds | the opponent holds | what it is |
| --- | --- | --- |
| 3 | 0 | a maximization for one seat, with no hidden state |
| 1 | 2 | the move is forced, then the opponent maximizes alone |
| 2 | 1 | **the only case with hidden state**: one real decision, against a belief |

In the third case the opponent's single card is forced once it can be played, so the mover faces a
decision problem rather than a game -- which is why it is exact **given the belief** and not exact
outright. That card is whatever survived the opponent's earlier choices, so the belief is a function
of their strategy, and §7's second open question is how it is iterated.

**Values are a utility over the board the play leaves**, which the pone maximizes and the dealer
minimizes. `exact_pair` carries each seat's points separately and settles a choice by
`utility[pone, dealer]`; `exact_value` is what that comes to when the table is a differential, and
not a second path (§4.3). The readable counterpart of `jit/tail.exact_pair`, and what it is
checked against.

**`base` and `needs` mean exactly what they mean in the kernel.** `base` is what has already been
paid on the way to this position and `needs` is what each seat still needs from here, so a board
enters as a shift of the table's indices rather than as a number added afterwards (§4.3b). Utility
does not add the way points do, so a prefix cannot be scored separately and summed -- every
comparison inside the walk sees the whole total, which is what `jit/tail.exact_pair` carries
`runs` for and what an affine table hides by cancelling.

What the shows add is the leaf's business, not this module's.
"""
import numpy as np

from version_6.src.jit import awards as tariff
from version_6.src.jit import hand as order
from version_6.src.jit.cards import rank_of
from version_6.src.model import boundary
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import Size

def by_rank(cards, size: Size) -> tuple:
    """
    One card per distinct rank, because the play reads no suit.

    Offering both of a pair as separate actions weights the move by the accident of holding two,
    which is the same reason `jit/play.playable_ranks` deduplicates.
    """
    seen, out = set(), []
    for card in sorted(cards):
        rank = int(rank_of(card, size.suits))
        if rank not in seen:
            seen.add(rank)
            out.append(card)
    return tuple(out)


def _pegs(awards) -> int:
    """What a block of awards is worth to the pone."""
    return sum(one.points if one.seat is Seat.PONE else -one.points for one in awards)


def absorbed(awards, base, needs) -> tuple:
    """
    What `awards` pays each seat from `base`, in order, stopping where a seat reaches its need.

    Returns `(pair, over)`: what was actually earned, and whether the hand ended inside the block.
    A block can carry several awards and the hand ends at the first one that crosses, so the rest
    of that block is never earned either.

    **Through `jit/hand.walk`, which is the one statement of that rule.** The kernels reach it the
    same way -- `jit/line.walked` from a packed line, `jit/tail._paid_until` from an award block --
    so a readable walk and a compiled one cannot disagree about who won. Writing the loop again
    here is how a leaf acquires §5.6's ambiguous case, and `rules/hand.py` refuses it for the same
    reason one level up.
    """
    block = np.zeros((max(len(awards), 1), 3), dtype=np.int64)
    for at, one in enumerate(awards):
        block[at, tariff.SEAT] = order.PONE if one.seat is Seat.PONE else order.DEALER
        block[at, tariff.POINTS] = one.points
    seen = np.zeros(order.OUT_SLOTS, dtype=np.int64)
    order.walk(block, len(awards), base[0], base[1], needs[0], needs[1], seen)
    return ((int(seen[order.FINAL_PONE]) - base[0], int(seen[order.FINAL_DEALER]) - base[1]),
            int(seen[order.WINNER]) != tariff.NOBODY)


def reading(size: Size, utility=None, needs=None) -> tuple:
    """
    An objective and a crossing threshold, defaulted to the expected-points reading of the game.

    The default is `boundary.affine_utility` with a need no four-card tail can reach, which is
    the EV model: nothing is ever cut and the table is the point differential. **A default, not a
    separate path** -- the affine case is a table like any other (§4.3), so there is nothing here
    that only it can take.
    """
    table = boundary.affine_utility(size) if utility is None else utility
    return table, (boundary.needs_at(size) if needs is None else needs)


def exact_pair(play: Play, utility=None, base=(0, 0), needs=None) -> tuple:
    """
    The point **pair** the rest of the play yields, under whatever `utility` ranks outcomes.

    Minimax on utility: the pone maximizes `utility[pone, dealer]` and the dealer minimizes it.
    Returns `(pair, value)`, the pair being what this walk earned on top of `base`.

    **The comparison at every level sees the whole board**, not the subtree below it. The lays
    between the entry and a deeper node are as much a prefix as `base` is, and leaving them out is
    the same mistake one level down -- invisible under an affine table, where a prefix shifts every
    sibling alike and cancels, and wrong under one that bends or reads a crossing. That is what
    `run` carries here and `runs` carries in `jit/tail.exact_pair`.

    **The walk stops where a seat reaches what it needs.** A hand ends there and the rest of the
    play is never earned, so a line that crosses pays what it had paid and nothing after.

    **Valid only where the remaining play hides no decision**, which at ply six is every case: a
    seat holding one card has no choice, and a seat facing an empty opponent has nothing hidden
    from it. Called from further back it quietly assumes each seat can see the other's hand, which
    is not a worse answer but a different game's answer. `action_values` guards the entry point.
    """
    table, want = reading(play.size, utility, needs)
    got, over = absorbed(play.settle(), base, want)
    run = (base[0] + got[0], base[1] + got[1])
    if over or play.spent:
        return got, float(table[run[0], run[1]])
    seat = play.turn
    best, mark = None, None
    for card in by_rank(play.legal(seat), play.size):
        branch = play.copy()
        laid, done = absorbed(branch.lay(card), run, want)
        here = (run[0] + laid[0], run[1] + laid[1])
        if done:
            under, score = (0, 0), float(table[here[0], here[1]])
        else:
            under, score = exact_pair(branch, table, here, want)
        whole = (got[0] + laid[0] + under[0], got[1] + laid[1] + under[1])
        if mark is None or (score > mark if seat is Seat.PONE else score < mark):
            best, mark = whole, score
    if best is None:
        return got, float(table[run[0], run[1]])
    return best, mark


def exact_value(play: Play) -> int:
    """
    The pegging differential from here under optimal play by both seats, **with full information**.

    `exact_pair` read under a differential table, which is what an affine objective comes to -- so
    this is one path's affine reading and not a second walk. Returns the tail's own differential,
    taking no prefix, which is what every caller of it has always meant by the number.
    """
    (pone, dealer), _ = exact_pair(play)
    return pone - dealer


def below_under(utility=None, needs=None):
    """
    What follows one lay at ply six, as the evaluator `decision.Policy` takes.

    **Returns a utility and not a differential**, because the mover's choice is settled here and a
    kernel maximising points optimises the wrong thing the moment `W` bends (§4.3a). `base` is read
    off the state's own running board, so the comparison sees the whole total -- which is why
    `decision.position_of` keys on it.

    After the mover's choice the rest of a ply-6 subgame is forced -- a seat with one card has no
    decision -- so a full-information walk answers the same question a policy would, and
    `exact_pair` is valid here precisely because nothing below hides a choice.
    """
    def below(state, card, theirs):
        size = state.size
        left = len(state.held) + state.opponent_cards
        if left > 3:
            raise ValueError(
                f'{left} cards remain: this is the ply-6 model and it reaches no further back. '
                'Past three cards the opponent has choices of its own, so the play below a lay '
                'is a game rather than a forced line, and `exact_pair` would answer a different '
                'one.')
        table, want = reading(size, utility, needs)
        mine, yours = (state.held, theirs) if state.seat is Seat.PONE else (theirs, state.held)
        play = Play.resume(mine, yours, size, laid=state.laid, turn=state.seat,
                           floors=state.floors)
        base = tuple(state.scores)
        laid, done = absorbed(play.lay(card), base, want)
        here = (base[0] + laid[0], base[1] + laid[1])
        if done:
            return float(table[here[0], here[1]])
        return exact_pair(play, table, here, want)[1]

    return below


#: the expected-points evaluator, which is `below_under` read with a differential table
below = below_under()
