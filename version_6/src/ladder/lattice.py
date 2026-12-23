"""
The win rate a matchup implies, solved rather than played (DESIGN.md §5.6, §9.2, M14).

**A board-blind policy awards the same distribution at every board**, so a rating does not need
games at all. §4.3j is why the EV model is board-blind -- under it the window cannot reach the
target from a standing start, so one computation serves every board -- and what follows is
version_5's: sample a policy's *hands* once, then solve the lattice of boards exactly.

What a sample has to carry is two things and not one:

  * `joint[gp, gd]` -- how often a hand leaves the pone `gp` points and the dealer `gd`;
  * `first[x, y]` -- how often, when the pone needed `x`, the dealer needed `y`, and both got
    there, the pone got there first.

**The second is not derivable from the first**, which is §5.6 and the single most expensive thing
version_4 got wrong: when both seats would cross, the winner is whoever crossed first, and two
hands with identical totals can have different winners. `rules/hand.ladder` answers it for every
board at once, so one walk of a hand's awards fills a whole row of `first`.

**The lattice is a DAG and so one pass solves it exactly.** A hand awards at least one point --
the last card always pays somebody -- so every successor has a strictly greater total, and
sweeping totals downwards means a board is only ever read after it is solved. There is no
iteration here, no tolerance, and no convergence to state: the answer is the recurrence's.

**Against paired games this is the same question asked without the variance.** A paired observation
spends a whole game to learn one bit; this spends a hand to learn where that hand leaves the board,
and the boards are then solved rather than sampled. What it cannot do is rate a **board-aware**
rung, whose hand distribution is a function of the board it was dealt at -- so M16's bands are the
ladder's business and this is the EV model's. The sample's own error remains and is the only error
here, which is what `hands` buys.
"""
import numpy as np

from version_6.src.game import driver
from version_6.src.model import boundary
from version_6.src.rules import deck
from version_6.src.rules.seats import Player
from version_6.src.rules.size import Size

#: the seats a hero can hold, as the axis of the solved lattice. A hand alternates them, so a
#: board is two states and not one
HERO_PONE, HERO_DEALER = 0, 1


class Outcomes:
    """
    What a matchup does to a board, sampled once and good for every board.

    Held as counts rather than shares so two samples add, which is what makes a longer run a
    continuation rather than a second measurement.
    """

    __slots__ = ('size', 'joint', 'first', 'hands')

    def __init__(self, size: Size, joint, first, hands: int):
        self.size = size
        #: `[pone points, dealer points]`, over the hands sampled
        self.joint = joint
        #: `[pone's need, dealer's need]`: of the hands where both would cross, how many had the
        #: pone there first. Read against `both`, which is what says how many that was
        self.first = first
        self.hands = hands

    @property
    def both(self) -> np.ndarray:
        """How many hands cross both needs, per `(pone's need, dealer's need)`."""
        return np.cumsum(np.cumsum(self.joint[::-1, ::-1], axis=0), axis=1)[::-1, ::-1]

    def __add__(self, other) -> 'Outcomes':
        if other.size != self.size:
            raise ValueError(f'{self.size} and {other.size} are not the same deck')
        return Outcomes(self.size, self.joint + other.joint, self.first + other.first,
                        self.hands + other.hands)

    def __repr__(self) -> str:
        spread = self.joint.sum(axis=1) @ np.arange(self.joint.shape[0])
        other = self.joint.sum(axis=0) @ np.arange(self.joint.shape[1])
        return (f'<Outcomes over {self.hands:,} hands, pone {spread / max(self.hands, 1):.2f} '
                f'dealer {other / max(self.hands, 1):.2f}>')


def sampled(pone, dealer, size: Size, hands: int, seed: int = 0) -> Outcomes:
    """
    Play `hands` hands with these two in these two seats, and tally what they did to a board.

    **Dealt at nil-nil and true everywhere**, which is the assumption this whole module rests on:
    a board-blind policy cannot read the board, so where the hand is dealt changes nothing about
    what it awards. A rung that reads the board would need one sample per board and would be
    better rated by playing it (§9.2).

    The two seats are named rather than alternated because that is what a sample is *of*: a
    matchup is two distributions, one per seating, and the lattice alternates between them.
    """
    width = size.target + 1
    joint = np.zeros((width, width), dtype=np.int64)
    first = np.zeros((width, width), dtype=np.int64)
    people = {Player.FIRST: pone, Player.SECOND: dealer}
    board = driver.nil(size)
    deck.seed(seed)
    for _ in range(hands):
        _, hand = driver.play_hand(people, Player.SECOND, size, board)
        rungs, got_pone, got_dealer = hand.ladder()
        joint[got_pone, got_dealer] += 1
        if got_pone and got_dealer:
            #: one walk, one row of the race: the pone was first from every `(x, y)` where it
            #: reached `x` before the dealer had reached `y`
            reach = rungs[1:got_pone + 1]
            first[1:got_pone + 1, 1:got_dealer + 1] += (
                reach[:, None] < np.arange(1, got_dealer + 1)[None, :])
    return Outcomes(size, joint, first, hands)


def _share(outcomes: Outcomes) -> tuple:
    """The distinct outcomes a hand can have, as `(pone points, dealer points, how often)`."""
    rows, cols = np.nonzero(outcomes.joint)
    return rows, cols, outcomes.joint[rows, cols] / outcomes.joint.sum()


def _pone_first(outcomes: Outcomes) -> np.ndarray:
    """`P(the pone crossed first | both crossed)`, per `(pone's need, dealer's need)`."""
    both = outcomes.both
    return np.divide(outcomes.first, both, out=np.full(both.shape, 0.5, dtype=np.float64),
                     where=both > 0)


def solved(as_pone: Outcomes, as_dealer: Outcomes) -> np.ndarray:
    """
    The hero's probability of winning from every board, as `values[hero, villain, seat]`.

    `seat` is the role the **hero** holds for the hand about to be played, which is the only thing
    a hand moves: the same person is still the hero afterwards and what alternates is the chair.
    Both samples are needed because a matchup is not symmetric -- what the hero does as the pone
    is a different distribution from what it does as the dealer, and averaging the two would rate
    a player who switches policies with the deal.

    Swept by descending total, which is exact in one pass: a hand pays at least a point, so every
    successor is already solved when a board is reached.
    """
    size = as_pone.size
    target = size.target
    out = np.zeros((target, target, 2), dtype=np.float64)
    feeds = {HERO_PONE: (_share(as_pone), _pone_first(as_pone)),
             HERO_DEALER: (_share(as_dealer), _pone_first(as_dealer))}

    for total in range(2 * target - 2, -1, -1):
        hero = np.arange(max(0, total - target + 1), min(total, target - 1) + 1)
        villain = total - hero
        needs_hero, needs_villain = target - hero, target - villain
        for seat in (HERO_PONE, HERO_DEALER):
            (rows, cols, share), race = feeds[seat]
            #: the hero's gain and the villain's, by which chair the hero is in this hand
            mine, theirs = (rows, cols) if seat == HERO_PONE else (cols, rows)
            #: and the race is always indexed by the pone's need first
            ours = needs_hero if seat == HERO_PONE else needs_villain
            yours = needs_villain if seat == HERO_PONE else needs_hero
            running = np.zeros(hero.shape[0])
            for at in range(rows.shape[0]):
                got, lost = int(mine[at]), int(theirs[at])
                won = got >= needs_hero
                fell = lost >= needs_villain
                #: where neither crosses, the hand is a move and the next one swaps the chairs
                after = out[np.clip(hero + got, 0, target - 1),
                            np.clip(villain + lost, 0, target - 1), 1 - seat]
                chance = np.where(won, 1.0, np.where(fell, 0.0, after))
                tied = won & fell
                if tied.any():
                    #: both there, so §5.6 decides it: the race, read from the pone's need and
                    #: the dealer's, and flipped where the hero is the one chasing
                    race_at = race[np.clip(ours, 1, target), np.clip(yours, 1, target)]
                    chance = np.where(tied, race_at if seat == HERO_PONE else 1.0 - race_at,
                                      chance)
                running += share[at] * chance
            out[hero, villain, seat] = running
    return out


def objective(values, size: Size, board=(0, 0)) -> np.ndarray:
    """
    `W` for a window dealt at `board`: the pone's chance of winning, as a solve indexes it.

    `values` is what `solved` returns. **The board enters twice.** §4.3b builds no board into a
    window, so the table is indexed by what the window awarded each seat and the board is the
    shift that says where those awards land; `boundary.needs_at` is the second entry and says
    where the hand stops. Below both needs the hand is a move and the chairs swap, so the pone of
    this hand reads the next board as the dealer -- which is the one place a sign error here would
    be invisible, since both readings are plausible numbers near a half.

    **At nil-nil this is the absolute table, and that is the one a served model reads.**
    `discard.value_under` walks from the real scores and `ply6.below_under` stops at the target,
    so both index `W` at the board itself rather than at what a window awarded. One table then
    serves every board and what is per-board is the model. The shifted form is the boundary's
    alone (§4.3b), and the two are the same object only at `(0, 0)`.

    **Cells at or past both needs are unreachable**, so which of them wins there is not a choice
    this has to make: a walk stops on the award that crosses, that award pays one seat, and the
    other was below its need the instant before.

    **This is the whole of the bootstrap version_5 planned a module for** (DISPOSITION.md): `W` at
    a board the loop has not reached is `solved`'s own answer, read at a shift.
    """
    target = size.target
    got = np.arange(boundary.board_width(size))
    want = boundary.needs_at(size, board)
    after = values[np.ix_(np.clip(board[0] + got, 0, target - 1),
                          np.clip(board[1] + got, 0, target - 1))]
    out = np.array(after[:, :, HERO_DEALER], dtype=np.float64)
    out[:, got >= want[1]] = 0.0
    out[got >= want[0], :] = 1.0
    return out


def winrate(hero, villain, size: Size, hands: int = 20_000, seed: int = 0,
            board=None) -> float:
    """
    What share of games the hero takes, over the two deals, with no game played.

    The board defaults to nil-nil and the two deals are averaged, which is §9.2's pairing arrived
    at from the other side: who deals first is worth more than any difference being measured, so a
    rating that does not hold it fixed spends its evidence on the deal.
    """
    at = driver.nil(size) if board is None else tuple(board)
    got = solved(sampled(hero, villain, size, hands, seed),
                 sampled(villain, hero, size, hands, seed))
    return float(got[at[0], at[1]].mean())
