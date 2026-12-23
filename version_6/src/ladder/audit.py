"""
What the model said a hand was worth, against what the hand paid (DESIGN.md §7.4, M14).

M14 accepts the EV model on two measurements and this is the second: a ladder number says it plays
better than version_5's, and this says the number it reports about itself is the number it earns.
The two are not the same claim. A model can rank its fifteen splits perfectly and be wrong about
what any of them is worth, and nothing that fits it would notice -- the alternation reads an
argmax, and the absolute level cannot change one.

**Four terms and not one total**, because the four fail for different reasons and a wrong total
says only that something is. `discard.value_of` is `pegging + own_show - their_show` and the crib
to whoever holds it, and every one of those is separately observable in a played hand:
`rules/hand.pegs` awards the play by seat and `rules/hand.shows` counts the three hands.

  * `own_show` is exact given the keep, so **its residual is the control**. The model averages the
    cut over the cards the hero cannot see and the driver cuts from the ones nobody was dealt,
    which have the same mean -- so a residual here is the harness, the orientation or the seating
    join, and is not the model. An audit without that arm reports a number nobody can act on.
  * `their_show` is §4.3e's class-level conditional, measured there against a placeholder.
  * `crib` is §4.3f's first-order reweight, which is the term that does not improve with sampling.
  * `pegging` is the solve read against the belief, **and it is left whole**. The lays played are
    the head's inside the window and the ply-6 model's past it (§4.1a), so this residual is the
    belief's error and the window's truncation together. Which of the two it is, is §7.1's
    question; separating it needs a second bot rather than a second tally, and step 6's number is
    what should decide whether that is worth building.

**Heels is a fifth row the model does not price at all**, carried here so that it is confirmed
rather than discovered. The model prices from the board the hand stands at after the cut (§4.3j),
so the dealer's two for a jack is outside its claim -- and, like `their_show`, it is the same for
all fifteen splits and so could never change which one wins. Declared in advance it is a second
control; folded into a total it is an unexplained bias of about a sixth of a point.

**Read uncapped, through `pegs` and `shows` and never through `resolve`.** `resolve` stops a hand
where a seat reaches the target. At `STANDARD` nothing reaches it from nil-nil, but at the reduced
sizes a single hand can, and that would truncate the very quantity being compared -- the model's
own reading does not cap either.

**This is not `ladder/lattice.py` with another tally.** That module samples a matchup's hands to
solve the boards it implies and wants only where a hand left the board; this wants what each seat
was told beforehand, which is a question only a model can answer and only about its own throw. So
it asks the bot through `bot/solved.expected` rather than reaching into the model, and a rung that
cannot answer is refused instead of silently scored as though it had.
"""
import numpy as np

from version_6.src.game import driver
from version_6.src.rules import deck
from version_6.src.rules.seats import SEAT_SLOTS, Player, Seat, seating, slot_of
from version_6.src.rules.size import Size

#: the four the model prices a split from, in `discard.Terms` order and its orientations
TERMS = ('pegging', 'own_show', 'their_show', 'crib')

#: and the two rows that are not terms: what the cut paid, which the model does not claim, and the
#: objective over all of them, which is what `throws` publishes
ROWS = TERMS + ('heels', 'total')


def _combined(row, seat: Seat) -> float:
    """`discard.value_of` over a row of terms: the dealer takes the crib and the pone concedes it."""
    sign = 1.0 if seat == Seat.DEALER else -1.0
    return float(row[0] + row[1] - row[2] + sign * row[3] + row[4])


def _paid(hand) -> dict:
    """
    What the hand paid each seat, by slot, as a row over `ROWS`.

    The pegging is a differential because the model's term is one; the shows are points to
    whoever counted them; the crib is unsigned and the objective signs it, which is the one
    place this file and `discard.value_of` have to agree and the reason `_combined` is written
    once for both sides of the comparison.
    """
    pegs = np.zeros(len(SEAT_SLOTS))
    for seat, points, _ in hand.pegs:
        pegs[slot_of(seat)] += points
    shows = hand.shows()
    cut = float(sum(points for _, points, _ in hand.heels))
    out = {}
    for seat in SEAT_SLOTS:
        slot, other = slot_of(seat), 1 - slot_of(seat)
        row = np.array([pegs[slot] - pegs[other], float(shows[slot]), float(shows[other]),
                        float(shows[2]), cut if seat == Seat.DEALER else -cut, 0.0])
        row[-1] = _combined(row, seat)
        out[slot] = row
    return out


def _said(who, cards, seat: Seat, throw) -> np.ndarray:
    """And what the seat was told beforehand, as the same row. Heels is zero because it is."""
    got = who.expected(cards, seat, throw)
    row = np.array([float(got[name]) for name in TERMS] + [0.0, 0.0])
    row[-1] = _combined(row, seat)
    return row


class Residuals:
    """
    What a sample of hands said and what it paid, as sums rather than means.

    Held as sums so **two samples add**, which is what makes a longer audit a continuation of a
    shorter one rather than a second measurement -- and what lets a sharded run be the sum of its
    shards. The square of each hand's residual is carried beside them, because the question an
    audit answers is whether a gap is larger than its own noise and a mean cannot say.
    """

    __slots__ = ('size', 'hands', 'said', 'paid', 'square')

    def __init__(self, size: Size, hands: int, said: dict, paid: dict, square: dict):
        self.size = size
        self.hands = int(hands)
        #: `{seat slot: row over ROWS}`, summed over the hands
        self.said = {slot: np.asarray(said[slot], dtype=np.float64) for slot in said}
        self.paid = {slot: np.asarray(paid[slot], dtype=np.float64) for slot in paid}
        #: the sum of `(paid - said) ** 2` a hand, which is what the standard error needs
        self.square = {slot: np.asarray(square[slot], dtype=np.float64) for slot in square}

    def __add__(self, other) -> 'Residuals':
        if other.size != self.size:
            raise ValueError(f'{self.size} and {other.size} are not the same deck')
        return Residuals(self.size, self.hands + other.hands,
                         {slot: self.said[slot] + other.said[slot] for slot in self.said},
                         {slot: self.paid[slot] + other.paid[slot] for slot in self.paid},
                         {slot: self.square[slot] + other.square[slot] for slot in self.square})

    def gap(self, seat: Seat) -> np.ndarray:
        """The residual: what the hands paid less what the model said, a hand, over `ROWS`."""
        slot = slot_of(seat)
        return (self.paid[slot] - self.said[slot]) / max(self.hands, 1)

    def error(self, seat: Seat) -> np.ndarray:
        """
        The standard error of each residual, which is what says whether a gap is a finding.

        Over the per-hand residual and not over what was paid: the two are paired by construction
        -- one hand produces both numbers -- so differencing first is what removes the variance
        the deal itself contributes, and it is most of it.
        """
        slot = slot_of(seat)
        if self.hands < 2:
            return np.full(len(ROWS), np.inf)
        mean = self.gap(seat)
        spread = np.maximum(self.square[slot] / self.hands - mean ** 2, 0.0)
        return np.sqrt(spread / self.hands)

    def table(self) -> str:
        """The residuals as a reader wants them: each seat, each row, the gap and its error."""
        out = [f'{self.hands:,} hands at {self.size.deck}-card deck',
               f'{"":<11}{"said":>9}{"paid":>9}{"gap":>9}{"+/-":>8}']
        for seat in SEAT_SLOTS:
            slot = slot_of(seat)
            said, paid = self.said[slot] / max(self.hands, 1), self.paid[slot] / max(self.hands, 1)
            gap, error = self.gap(seat), self.error(seat)
            out.append(f'  {seat.name.lower()}')
            for at, name in enumerate(ROWS):
                out.append(f'    {name:<9}{said[at]:>9.4f}{paid[at]:>9.4f}'
                           f'{gap[at]:>+9.4f}{error[at]:>8.4f}')
        return '\n'.join(out)

    def __repr__(self) -> str:
        gap = self.gap(Seat.PONE)[-1]
        return f'<Residuals over {self.hands:,} hands, pone total {gap:+.4f}>'


def audited(pone, dealer, size: Size, hands: int, seed: int = 0) -> Residuals:
    """
    Play `hands` hands with these two in these two seats, and tally what each was told against
    what it was paid.

    **Both seats are audited from one hand**, because they are two different conditional
    expectations of the same deal and each is a claim the model made. They are not independent
    observations and nothing here treats them as such: the two are reported side by side and the
    standard errors are each seat's own.

    **Dealt at nil-nil**, like `ladder/lattice.py` and for the same reason -- the EV model is
    board-blind (§4.3j), so where a hand is dealt changes nothing it would say or do.

    `seed` fixes the deals. The bots carry streams of their own, which a caller reseeds where it
    wants an audit repeatable: a `Mixture` is played by drawing from it, so the pegging is the one
    part of a hand that is not a function of the deal alone.
    """
    if not (hasattr(pone, 'expected') and hasattr(dealer, 'expected')):
        raise TypeError('an audit compares what a model said to what it was paid, and a rung that '
                        'cannot say what it expected cannot be audited')
    people = {Player.FIRST: pone, Player.SECOND: dealer}
    roles = seating(Player.SECOND)
    board = driver.nil(size)
    slots = [slot_of(seat) for seat in SEAT_SLOTS]
    said = {slot: np.zeros(len(ROWS)) for slot in slots}
    paid = {slot: np.zeros(len(ROWS)) for slot in slots}
    square = {slot: np.zeros(len(ROWS)) for slot in slots}

    deck.seed(seed)
    for _ in range(hands):
        record, hand = driver.play_hand(people, Player.SECOND, size, board)
        got = _paid(hand)
        for seat in SEAT_SLOTS:
            slot = slot_of(seat)
            cards = record.pone if seat == Seat.PONE else record.dealer
            mine = _said(people[roles[seat]], cards, seat, record.thrown[slot])
            said[slot] += mine
            paid[slot] += got[slot]
            square[slot] += (got[slot] - mine) ** 2
    return Residuals(size, hands, said, paid, square)
