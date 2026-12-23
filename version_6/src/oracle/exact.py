"""
Exhaustive answers, where the game is small enough to have them (DESIGN.md §7.2, §7.3).

§7.3 gives the constants one authority -- the oracle -- and two methods: **exact at reduced sizes,
sampled at full size**. `score.py` is the sampled half; this is the exact one.

**A conditioning error hides comfortably inside sampling noise.** version_4's shows read 4.11 high
through the flush and about +0.064 through nobs, and neither was visible against a sampled
reference: they were found by playing real hands and noticing a discrepancy the sample could not
have resolved. An exhaustive answer has no noise to hide in.

**What this is independent of.** §4.5 rule 3 forbids importing the model, so nothing here reads a
solver's table, a quotient class or a cached constant -- it enumerates cards and counts them. It is
*not* independent of the rules, and is not meant to be: the rules are the shared ground truth and
the model is what gets checked against this.
"""
import itertools
import math

from version_6.src.jit import awards
from version_6.src.jit.awards import PER_HEELS
from version_6.src.rules import show as counting
from version_6.src.rules.size import Size


def every_holding(size: Size, held: int) -> tuple:
    """
    Every holding of `held` cards, as **cards** rather than classes. Enumerated, not sampled.

    Deliberately not named for the ladder's `holdings`, which enumerates the quotient classes a
    solver works in. §4.5 rule 3 forbids this package from importing the model, so the oracle counts
    cards for itself -- and that independence is what makes a disagreement between them informative.
    """
    return tuple(itertools.combinations(range(size.deck), held))


def show_distribution(size: Size, keep, is_crib: bool = False) -> dict:
    """`points -> how many starters give them`, over every starter this keep allows."""
    out: dict = {}
    for starter in range(size.deck):
        if starter in keep:
            continue
        got = counting.score(keep, starter, size, is_crib=is_crib)
        out[got] = out.get(got, 0) + 1
    return out


def mean_show(size: Size, keep, is_crib: bool = False) -> float:
    """What a keep counts on average, over every starter. Exact."""
    got = show_distribution(size, keep, is_crib=is_crib)
    total = sum(got.values())
    return sum(points * n for points, n in got.items()) / total


def flush_rate(size: Size, held: int) -> float:
    """
    How often a holding of `held` cards is all one suit. Exact, by enumeration.

    `flush_rate_closed` is the same number in closed form, and the two disagreeing means the
    enumeration or the formula is wrong -- which is the point of having both.
    """
    hits = 0
    for cards in every_holding(size, held):
        if len({card % size.suits for card in cards}) == 1:
            hits += 1
    return hits / math.comb(size.deck, held)


def flush_rate_closed(size: Size, held: int) -> float:
    """`suits * C(ranks, held) / C(deck, held)`, for checking `flush_rate` against."""
    if held > size.ranks:
        return 0.0
    return size.suits * math.comb(size.ranks, held) / math.comb(size.deck, held)


def best_show(size: Size, is_crib: bool = False) -> tuple:
    """
    The highest a holding can count, and one holding that does it. Exhaustive over keeps.

    At the standard size this is the twenty-nine everybody already knows, which makes it the one
    structural constant a reader can check without trusting anything here.
    """
    best, where = -1, None
    for keep in every_holding(size, size.kept):
        got = counting.against_every_starter(keep, size, is_crib=is_crib)
        for starter in range(size.deck):
            if got[starter] > best:
                best, where = int(got[starter]), (keep, starter)
    return best, where


def most_in_one_hand(size: Size) -> int:
    """
    An **upper bound** on what one seat can take in a single hand. Structural, not observed.

    Quoting a largest *observed* hand instead is how a ladder ends up too short for a line nobody
    happened to sample, so this errs the other way: the dealer's heels, a generous allowance for the
    play, its own show and the crib, every term at its own maximum whether or not they can co-occur.

    **It is loose and that costs something.** A bound this slack calls almost any board close enough
    for §5.6's ordering to matter, which is safe and not useful. Tightening it means enumerating the
    play's maximum rather than bounding it, which is affordable at the reduced sizes and is left
    until something needs the tighter number.
    """
    show, _ = best_show(size)
    crib, _ = best_show(size, is_crib=True)
    #: every lay bounded by a fifteen, a pair royal, a run of everything laid, and closing the count
    per_lay = awards.PER_FIFTEEN + awards.PER_PAIR * 6 + 2 * size.kept + awards.PER_LIMIT
    return awards.PER_HEELS + 2 * size.kept * per_lay + show + crib


def differential(pone: int, dealer: int) -> int:
    """
    The expected-points objective: what the board is worth to the pone.

    **The oracle's own, not `model/boundary.affine_utility`.** §4.5 rule 3 forbids importing the
    model, and an objective borrowed from the thing being checked is one more place the two cannot
    disagree. A caller comparing the two passes the model's table in as `worth` instead.
    """
    return pone - dealer


def walked_in_order(rows, board, size: Size, needs=None) -> dict:
    """
    Apply `(seat, points)` rows in order from `board`, stopping at the first crossing.

    **Written out rather than delegated**, which §4.5 rule 3 both permits and requires: the oracle
    cannot import the model, and a reference that shared an implementation with the thing it checks
    could not disagree with it about the shared part. This is the independent statement of the
    stopping rule that `jit/hand.walk` is checked against -- and `jit/hand.walk` is now the only
    statement on the model's side, so this is the only thing left that can disagree with it.

    **One need per seat**, defaulting to the target for both. A window is built without a board, so
    an objective indexed by window-relative points has the board enter as a shift of its indices,
    and the two seats are shifted by different amounts (§4.3b). A single number is right at a board
    of `(0, 0)` and at no other, so the general form is what the oracle states.

    A board handed in already decided stops at once and earns nothing, because the play ends hands
    too and what it leaves behind is sometimes a win rather than a position.
    """
    want = (size.target, size.target) if needs is None else (int(needs[0]), int(needs[1]))
    score = [int(board[0]), int(board[1])]
    for seat in (0, 1):
        if score[seat] >= want[seat]:
            return {'pone': score[0], 'dealer': score[1], 'winner': seat, 'stopped': 0}
    for at, (seat, points) in enumerate(rows):
        score[seat] += points
        for who in (0, 1):
            if score[who] >= want[who]:
                return {'pone': score[0], 'dealer': score[1], 'winner': who, 'stopped': at}
    return {'pone': score[0], 'dealer': score[1], 'winner': -1, 'stopped': len(rows)}


def resolve_in_order(heels: bool, pegs, shows, board, size: Size, needs=None) -> dict:
    """
    Assemble §5.3's order and walk it from `board`. Slowly and obviously.

    `pegs` is `(seat slot, points)` per award in the order they were earned; `shows` is the pone's,
    the dealer's and the crib's. Events 0 and 1 score nothing and do not appear.
    """
    rows = []
    if heels:
        rows.append((1, PER_HEELS))
    rows.extend((int(seat), int(points)) for seat, points in pegs)
    rows.append((0, int(shows[0])))
    rows.append((1, int(shows[1])))
    rows.append((1, int(shows[2])))
    return walked_in_order(rows, board, size, needs)


def play_pair_by_enumeration(size: Size, pone, dealer, laid=(), turn=None, worth=None,
                             base=(0, 0), needs=None) -> tuple:
    """
    The point **pair** the play yields under optimal play, by enumerating sequences.

    **A second derivation of what `jit/tail.exact_pair` and `model/ply6.exact_pair` compute**, and
    the one the curved path did not have. §4.5 rule 3 forbids the oracle from importing the model,
    so this walks the rules itself and builds the game tree explicitly, with backward induction over
    enumerated branches rather than through a compiled stack. Two implementations that agree are
    worth more than one that is argued for; one implementation checked against nothing is worth
    less than either.

    `worth(pone, dealer)` ranks outcomes and defaults to `differential`, which is the
    expected-points reading. **A callable and not a table**, so that the objective is visibly a
    function of the board here rather than an array somebody else's kernel knows how to index --
    a caller comparing against the model passes `table.__getitem__`-style access in as a lambda.

    `base` is what has already been paid on the way in and `needs` what each seat still needs, both
    in whatever frame `worth` is indexed by. Utility does not add the way points do, so the prefix
    goes in rather than being summed on afterwards, and **every comparison sees the whole total** --
    including the lays between the entry and a deeper node, which an affine objective lets you get
    away with omitting because they shift every sibling alike.

    Returns `(pair, value)`, the pair being what this walk earned on top of `base`.
    """
    from version_6.src.rules.play import Play
    from version_6.src.rules.seats import Seat

    rank = differential if worth is None else worth
    want = (size.target, size.target) if needs is None else (int(needs[0]), int(needs[1]))
    start = Play.resume(pone, dealer, size, laid=laid, turn=turn or Seat.PONE)

    def rows_of(awards):
        return [(0 if one.seat is Seat.PONE else 1, int(one.points)) for one in awards]

    def absorb(awards, run):
        got = walked_in_order(rows_of(awards), run, size, want)
        return ((got['pone'], got['dealer']), got['winner'] >= 0)

    def walk(play, run):
        """Returns `(board the line ends on, what it is worth)`, the board being absolute."""
        here, over = absorb(play.settle(), run)
        if over or play.spent:
            return here, rank(here[0], here[1])
        seat = play.turn
        seen, options = set(), []
        for card in sorted(play.legal(seat)):
            if card // size.suits in seen:
                continue
            seen.add(card // size.suits)
            branch = play.copy()
            after, done = absorb(branch.lay(card), here)
            options.append((after, rank(after[0], after[1])) if done else walk(branch, after))
        if not options:
            return here, rank(here[0], here[1])
        pick = max if seat is Seat.PONE else min
        return pick(options, key=lambda one: one[1])

    ends, value = walk(start, (int(base[0]), int(base[1])))
    return (ends[0] - int(base[0]), ends[1] - int(base[1])), value


def play_value_by_enumeration(size: Size, pone, dealer, laid=(), turn=None) -> int:
    """
    The pegging differential under optimal play.

    `play_pair_by_enumeration` read under `differential`, which is what an affine objective comes
    to -- so this is one walk's affine reading and not a second enumeration (§4.3). The pone
    maximizes the differential and the dealer minimizes it, which is §4.2's one orientation.
    """
    (got, lost), _ = play_pair_by_enumeration(size, pone, dealer, laid, turn)
    return got - lost
