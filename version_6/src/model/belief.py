"""
What a seat thinks the opponent might hold, as a value with an identity (DESIGN.md §4.2).

**A belief is passed in, not derived.** The tail used to build its own from `unseen()`, which made
it impossible for a caller to supply the reach-weighted distribution §2.3 measured at 5.4 rating
points -- the hook existed in version_5 and defaulted to uniform, and §4.2 records that the failure
was not a missing abstraction. This is the abstraction being used rather than built.

**The identity is half the point.** A policy caches a decision, and a decision is a function of the
position *and* of what the seat believes about the opponent. Keying on the position alone would
serve one belief's answer to another belief's question; keying on the belief's contents would cost
more than the lookup saves. So a belief carries a `name` that stands for its contents, and the
source that built it decides how coarse that name is:

  * `deck` names the pool it drew from, which differs per deal, so nothing is shared between deals
    -- which is correct, because the distributions genuinely differ.
  * a belief handed down from the head names the node it came from, and every deal reaching that
    node shares it.

**This is where the starter, the gone cards and the floors go.** None of them changes the value of
a position whose holdings are both known: in `jit/play.py` the floors are written by `decline` and
read only by `floor_of` and `consistent`, which is inference and not a rule, and the starter and
the gone cards never reach the kernel at all. What they do is narrow what the opponent can hold.
Carrying them in the position key made two identical decisions look different; carrying them here
says what they actually are.
"""
import itertools

import numpy as np

from version_6.src.jit import indexing
from version_6.src.jit.cards import rank_of
from version_6.src.rules.cards import ranks_in
from version_6.src.store import artifact


class Belief:
    """
    A distribution over the opponent's holdings, with the identity a policy caches against.

    `weights` maps a holding to its weight; nothing requires them to sum to one, since a reach is
    not a probability until it is normalized and `action_values` divides by the mass it is given.
    """

    __slots__ = ('weights', 'name', '_folded')

    def __init__(self, weights: dict, name):
        self.weights = weights
        #: hashable, and standing for the contents -- two beliefs sharing a name must be equal
        self.name = name
        self._folded = None

    def folded(self, size) -> dict:
        """
        The weights with suit-equivalent holdings merged, one representative carrying the class.

        **Exact, not an approximation.** Nothing the play scores reads a suit -- every use of one
        in `jit/play.py` is `rank_of` decoding a card -- so two holdings with the same rank multiset
        are worth the same from any position below. It survives the recursion too: permuting an
        opponent's suits leaves the unseen pool's rank multiset alone, so every belief built further
        down carries the same weights.

        Cached, because one belief is read once per action and the fold is the same each time. At
        the standard size a two-card belief falls from 990 holdings to 91 classes.
        """
        if self._folded is None:
            out: dict = {}
            seen: dict = {}
            for holding, weight in self.weights.items():
                key = ranks_in(holding, size)
                if key in seen:
                    out[seen[key]] += weight
                else:
                    seen[key] = holding
                    out[holding] = weight
            self._folded = out
        return self._folded

    def digest(self) -> str:
        """
        A stable digest of **what this belief is**, for an artifact to be keyed to.

        **Not the name.** The name is an in-process cache key, and is allowed to stand for the
        contents because the source that built it says so. A stored table outlives that promise:
        §4.2 records that version_5 keyed to "the belief itself rather than to the name of the
        model it came from", and keying to the name here would undo exactly that.

        Canonical because `store/artifact.py` requires it -- the holdings sorted, as an array of
        ranks, beside the weights in that order, so two equal beliefs digest alike on any machine
        and a dict's insertion order cannot reach the hash.
        """
        order = sorted(self.weights)
        held = max((len(one) for one in order), default=0)
        rows = np.full((len(order), held), -1, dtype=np.int64)
        mass = np.empty(len(order), dtype=np.float64)
        for at, holding in enumerate(order):
            rows[at, :len(holding)] = holding
            mass[at] = self.weights[holding]
        return artifact.digest_of('belief', rows, mass)

    def __len__(self) -> int:
        return len(self.weights)

    def __bool__(self) -> bool:
        return bool(self.weights)

    def __repr__(self) -> str:
        return f'<Belief {len(self.weights):,} holdings, named {self.name!r}>'


def deck(state, holds: int) -> Belief:
    """
    The opponent's holding, uniform over what this seat cannot account for.

    The **deck** prior, which §2.3 measured losing 5.4 rating points to a reach-weighted one. It is
    the default because it needs nothing but the public record, and it is the thing §4.2 exists to
    replace rather than the thing version_6 intends to ship.

    §4.4a's floors narrow it: a holding the play has **proved** the opponent cannot have is dropped
    rather than carried at zero weight, which is where the floors earn their place.

    **Its name is the pool**, because that is exactly what it depends on -- the starter, the cards
    already laid and the floor all enter by removing cards from it, and two states with the same
    pool have the same prior whatever route reached them.
    """
    size = state.size
    floor = state.opponent_floor
    pool = tuple(card for card in state.unseen()
                 if size.value(int(rank_of(card, size.suits))) > floor)
    return Belief({holding: 1.0 for holding in itertools.combinations(sorted(pool), holds)},
                  ('deck', pool, holds))


def _standing_for(ranks, taken, size) -> tuple:
    """
    A holding of these ranks built from cards nobody at the table is holding.

    A class is a rank multiset and the value reads nothing else, so any cards of those ranks will
    do -- **but they must not be cards the mover holds**, or the same card would be in play twice
    and the kernel would score a position that cannot occur.

    `None` where no such holding exists, because the empty holding is a real class -- the opponent
    with no cards left -- and returning `()` for both would drop it.
    """
    out, used = [], set(taken)
    for rank in ranks:
        for suit in range(size.suits):
            card = rank * size.suits + suit
            if card not in used:
                used.add(card)
                out.append(card)
                break
        else:
            return None
    return tuple(out)


def over_classes(state, holds: int, weights=None, name=None) -> Belief:
    """
    A belief stated over the opponent's rank classes. **The shape the head hands down.**

    `weights` is one number per `PEGGING` class of `holds` cards, in the ladder's index order, and
    defaults to uniform over the classes §4.4a's floor leaves possible. A reach from the head is
    passed here directly: it is already a distribution over classes, which is how the head carries
    its private axis, so nothing has to be converted on the way in.

    **Its name is coarse on purpose.** `deck` names the pool it drew from, which differs per deal
    and so shares nothing between them; this names the node and the floor, so every deal reaching
    the same public state shares one cached decision. That difference is the whole of what the
    separation buys, and it is available only because the position key no longer carries the
    starter, the gone cards or the floor.
    """
    size = state.size
    floor = state.opponent_floor
    out = {}
    for at, holding in enumerate(indexing.holdings(size, indexing.PEGGING, holds)):
        if holding is None:
            continue
        ranks = ranks_in(holding, size)
        if weights is None:
            if any(size.value(rank) <= floor for rank in ranks):
                continue
            weight = 1.0
        else:
            weight = float(weights[at])
            if weight == 0.0:
                continue
        cards = _standing_for(ranks, state.held, size)
        if cards is not None:
            out[cards] = weight
    if name is None:
        name = ('classes', tuple(state.laid), state.total, state.seat, floor, holds)
    return Belief(out, name)


def of_ranks(state, mass: dict, name) -> Belief:
    """
    A belief over the opponent's rank classes, given as `{ranks: weight}` with ranks a tuple.

    `over_classes` for a caller that already holds its classes as ranks rather than as one number
    per `PEGGING` index -- a posterior assembled class by class, as `bot/solved.py`'s tail does.
    Each class stands in as cards the mover is not holding, for the reason `_standing_for` gives.
    """
    out = {}
    for ranks, weight in mass.items():
        cards = _standing_for(ranks, state.held, state.size) if weight > 0.0 else None
        if cards is not None:
            out[cards] = out.get(cards, 0.0) + float(weight)
    return Belief(out, name)
