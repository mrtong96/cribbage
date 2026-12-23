"""
One decision under a belief, shared by the ply-5 and ply-6 models (DESIGN.md §4.1).

Both models do the same thing at their own depth: for each rank the mover could lay, average what
follows over what the opponent might hold, and take the best. **What differs is one function** --
what evaluates the position below the lay -- so that is the parameter and the rest is written once.

version_6's linter is what forced this. The two had `action_values`, `best_action` and `Policy`
each written twice with bodies that differed in a single call, which is §4.5 rule 7's case exactly:
not two names for one fact, but one piece of work stated twice, free to drift apart.

**No mixed strategy appears here.** Mixing pays against an opponent that can respond to the
distribution, and in the only ply-6 case with hidden state the opponent holds one card and plays it
or says go. The equilibrium lives in the *belief* -- the opponent's remaining cards are what
survived its own earlier choices -- which is §4.1's fixed point and §7's second open question.
"""
from version_6.src.jit.cards import rank_of
from version_6.src.rules.cards import of_rank, ranks_in
from version_6.src.rules.seats import Seat


def position_of(state) -> tuple:
    """
    **What the rules read**, as a hashable key. Half of what names a decision; the belief is the
    other half.

    Five fields, and the test for each is whether a kernel reads it: who is to act, what they hold,
    the live series, the count, and how many cards are still to come. Given both holdings these
    settle the playout and its score.

    What is deliberately absent is everything that only narrows *what the opponent might hold* --
    the starter, the cards already gone, and §4.4a's floors. Those travel in the belief, where
    `model/belief.py` says why. Keying on them made two identical decisions look different: measured
    across a pair of ply-4 leaves, the old card-bearing key shared **nothing at all** between deals.

    **The board is read, so the board is in the key** (§4.3a). It was not, and under an affine
    objective it need not have been: a prefix shifts every action's value by the same amount and
    cancels in the comparison, so one cached answer served every board. Under an objective that
    bends or that reads a crossing it does not cancel -- the same position two points from the
    target is a different decision -- and a key that leaves it out hands back an answer computed
    somewhere else. It costs nothing in hits where the board is constant, which is every caller
    that passes no board.

    **Ranks, not cards.** The play reads no suit, so a holding's suits cannot change the decision,
    and keying on them splits one answer into twenty-four.
    """
    return (state.seat, ranks_in(state.held, state.size), tuple(state.laid), state.total,
            state.opponent_cards, tuple(state.scores))


def action_values(state, below, belief) -> dict:
    """
    What each action is worth to the seat to act, as `{card: value}`.

    `below(state, card, theirs)` evaluates the position after the lay, given one candidate holding
    for the opponent. The seat sees `state` -- §6.1's projection -- and nothing else, so this is
    what a policy could compute rather than what an observer could.

    **Whatever `below` answers in, this averages**, which is why nothing here reads the objective.
    A utility propagates linearly, so the expectation of one over a belief is the right thing to
    take; `model/ply6.below_under` is what decides whether that utility is a point differential or
    something that bends.
    """
    if not belief:
        raise ValueError('the belief is empty: no holding survives what the play has proved')
    from version_6.src.model.ply6 import by_rank

    #: folded rather than enumerated, which is exact and is where the model's cost went (§8's M9)
    classes = belief.folded(state.size)
    mass = sum(classes.values())
    out = {}
    for card in by_rank(state.legal(), state.size):
        total = 0.0
        for theirs, weight in classes.items():
            total += weight * below(state, card, theirs)
        out[card] = total / mass
    return out


def best_action(state, below, belief):
    """
    The card to lay, and what it is worth. The pone maximizes, the dealer minimizes.

    One orientation whatever the objective: a utility is the pone's, so the dealer wanting less of
    it is the same statement as the dealer wanting fewer points (§4.2).
    """
    values = action_values(state, below, belief)
    pick = (max if state.seat is Seat.PONE else min)(values, key=values.get)
    return pick, values[pick]


class Policy:
    """
    One model's choices, computed once per `(position, belief)` and kept.

    **This is what turns §4.1's cost bound from false into true.** The bound says ply five costs no
    more than three times *the solved ply-6 model*, which presumes that model solved. An evaluation
    that recurses into a fresh ply-6 solve at every branch pays for one per branch instead:
    measured at **1,456x** rather than 3x. With the policy cached a branch is a lookup and a
    playout.

    **Both halves of the key, and no more.** The position is what the rules read and the belief's
    name stands for what the seat thinks the opponent holds. A decision is a function of exactly
    those two, so a key with less serves one belief's answer to another's question and a key with
    more -- the old one carried the starter, the gone cards and the floors -- splits one answer
    across every deal that reaches it.

    **What is stored is a rank, and what is returned is a card.** The position is keyed on ranks
    because the play reads no suit, so a cached entry cannot name a card: it would be a card of the
    right rank from whichever holding happened to be asked first, and the seat reading it may not
    hold that one. The rank is the decision; the card is this holding's way of making it.

    A dict rather than `jit/table.py` because the key is a Python tuple and this is the solver's
    outer loop. The compiled table is for an inner loop keyed on a packed word.

    **What is cached is the priced set**, so a served bot and a solver read one cache: `priced`
    is what a bot publishes and `best` is what a solver takes, and the two cannot disagree about
    what a position was worth.
    """

    __slots__ = ('_seen', '_below', '_believe', 'hits', 'misses')

    def __init__(self, below, believe):
        """`below(state, card, theirs)` evaluates one lay; `believe(state)` returns its `Belief`."""
        self._seen: dict = {}
        self._below = below
        self._believe = believe
        self.hits = 0
        self.misses = 0

    def priced(self, state) -> dict:
        """
        What every card this seat may lay is worth, as `{card: value}`, cached on the position.

        **The priced set and not the winner**, for the reason §4.6 gives one stage up, where
        `discard.choose` became `discard.split_values`: a served bot asked what the alternatives
        were worth would otherwise have to price them a second way, and a second way is a second
        answer. `best` is a reading of this rather than a computation beside it.
        """
        belief = self._believe(state)
        key = (position_of(state), belief.name)
        got = self._seen.get(key)
        if got is None:
            self.misses += 1
            got = {int(rank_of(card, state.size.suits)): value
                   for card, value in action_values(state, self._below, belief).items()}
            self._seen[key] = got
        else:
            self.hits += 1
        #: back onto the cards in hand, since what is stored is a rank: a cached entry cannot name
        #: a card, which would be one of the right rank from whichever holding asked first
        return {of_rank(state.held, rank, state.size): value for rank, value in got.items()}

    def best(self, state):
        got = self.priced(state)
        pick = (max if state.seat is Seat.PONE else min)(got, key=got.get)
        return pick, got[pick]

    def __len__(self) -> int:
        return len(self._seen)

    def __repr__(self) -> str:
        asked = self.hits + self.misses
        return (f'<Policy {len(self._seen):,} decisions, {self.hits:,}/{asked:,} hits>'
                if asked else '<Policy empty>')
