"""
How a review is phrased, for every renderer (DESIGN.md §13.4).

Shared because the terminal and the window must say the same thing about the same decision. Two
copies of this would drift, and the drift would be in the direction that matters: one renderer
would keep gating on the model's own uncertainty and the other would quietly start printing
decimals.

**Every number says how much it is worth.** §13.4 asks for buckets rather than four decimals of
false precision, for nothing to be reported below the model's own uncertainty at that state, and
for the interface to say which side of the sweep a board is on -- so `describe` prints the doubt
and the bar beside the cost rather than leaving a reader to assume they were checked.
"""
from __future__ import annotations

from version_5.src.gui.session import Turn
from version_5.src.rules import cards as cardmod
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat
from version_5.src.rules.size import STANDARD, Size
from version_5.src.trainer.review import POINTS, WIN

#: §13.4's buckets, in the unit the model optimised. A cost is named rather than printed to four
#: decimals, because the decimals imply a resolution the model does not have.
BUCKETS = ((0.005, 'fine'), (0.02, 'slight'), (float('inf'), 'clear error'))

#: what the two seats are called on screen. The opponent is whatever policy was handed in, and a
#: served model's class name is not a thing to show a person
NAMES = {Player.FIRST: 'you', Player.SECOND: 'the bot'}
POINT_BUCKETS = ((0.25, 'fine'), (1.0, 'slight'), (float('inf'), 'clear error'))


def bucket(cost: float, unit: str) -> str:
    for bar, name in (POINT_BUCKETS if unit == POINTS else BUCKETS):
        if cost < bar:
            return name
    return 'clear error'


def show_hand(held, size: Size, numbered: bool = False, order: bool = False) -> str:
    """
    A run of cards as symbols.

    `order` sorts them, and a **numbered hand always sorts**: `gui.human.shown` is the one order a
    position is read against, so a numbered list that did not use it would number the cards
    differently from the way they are parsed -- every position off by a card, every move still
    legal. A pile is left in the order it was laid, because that order is the information.
    """
    if numbered or order:
        held = sorted(int(card) for card in held)
    got = [cardmod.render(int(card), size) for card in held]
    if not numbered:
        return ' '.join(got)
    return '  '.join(f'[{n}] {one}' for n, one in enumerate(got, start=1))


def show_board(board: dict) -> str:
    return f'pone {board[Seat.PONE]} - dealer {board[Seat.DEALER]}'


def describe(review, size: Size = STANDARD) -> str:
    """One decision, in both units, with what is known about how much it is worth."""
    cost = review.cost
    if review.took_best:
        head = f'{review.kind}: took the best line'
    else:
        # **points first, always.** Win probability is the accurate unit and points is the
        # teachable one (§12.4); the headline is the one a person can act on, and "you gave up
        # 2.17 points" is what carries into the next hand. `W` follows where a solved board
        # supplied it, and is still what the cost is *gated* against wherever it is the unit the
        # model optimised -- displaying and gating are different questions
        both = (f'{cost.points:+.2f} pts' if not cost.priced
                else f'{cost.points:+.2f} pts / {cost.win:+.4f} W')
        # **named rather than implied.** "against 9H QS" reads as a comparison; what a person
        # needs from a mistake is the move they should have made, said as one
        head = (f'{review.kind}: {bucket(review.given_up(), review.unit)} -- {both}; '
                f'best was {_action(review.best, size)}, you {_action(review.chosen, size)}')
    tail = [review.doubt.value]
    if review.epsilon:
        tail.append(f'bar {review.epsilon:.5f} {review.unit}')
    if cost.error:
        tail.append(f'+/- {cost.error:.4f}')
    return f'{head}   [{"; ".join(tail)}]'


def _action(action, size: Size) -> str:
    if isinstance(action, (tuple, list)):
        return show_hand(action, size)
    return cardmod.render(int(action), size)


def show_turn(turn: Turn, size: Size = STANDARD, indent: str = '  ') -> str:
    """One finished hand: where it was played from, what it scored, and what it cost."""
    lines = [f'hand {turn.index} from {show_board(turn.board)}, '
             f'dealt by {turn.dealer.name.lower()}']
    for award in turn.record.awards:
        lines.append(f'{indent}{award.seat.name.lower():>6} +{award.points:<3} {award.reason}')
    lines.append(f'{indent}board now ' +
                 ', '.join(f'{who.name.lower()} {score}' for who, score in turn.running.items()))
    for who, got in turn.reviews.items():
        worth = [one for one in got if one.reportable()]
        if worth:
            lines.append(f'{indent}{who.name.lower()}:')
            lines.extend(f'{indent}  {describe(one, size)}' for one in worth)
    return '\n'.join(lines)
