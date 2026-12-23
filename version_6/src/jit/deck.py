"""
The deck, and dealing from it, compiled (DESIGN.md §3.1, §6.5, §6.6).

Chance rather than a rule, but it sits on the same side of §6.5's line as the play: a solver draws
millions of deals and walks each one, so this is the implementation and everything else calls it. A
readable dealer beside a fast one would mean the oracle sampled a different game from the one the
solver trained on, which is the kind of divergence nothing downstream would report.

**A partial Fisher-Yates rather than a full shuffle.** A hand needs `2 * dealt + 1` cards, so only
that many swaps are made -- thirteen instead of fifty-one at the standard size. Each still draws
from the whole remaining deck, so every card can reach the prefix; what is skipped is permuting the
tail among itself, which nothing reads.

**This draws from the generator `sampling.seed` owns**, without importing it. The two are one
thread-local stream, so a caller that seeds and then deals depends on a connection no import here
shows -- which is why it is said in both places.

Separate from `cards` deliberately. That module is per-card arithmetic with no dependencies and sits
under everything else in `jit/`; dealing needs an entropy source, and folding it in would hand that
dependency to every caller of `rank_of`.
"""
import numpy as np
from numba import njit


def fresh(size) -> np.ndarray:
    """An ordered deck of this size, for a caller that owns the array it shuffles."""
    return np.arange(size.deck, dtype=np.int64)


@njit(cache=True, inline='always')
def shuffle(deck, count):
    """
    Fill the first `count` entries of `deck` with a uniform sample of it, in place.

    Positions past `count` do change, because each swap draws from the whole remaining deck -- that
    is what makes the prefix uniform. What is saved is the swaps for the tail, not the writes.

    The draw is `random() * remaining` rather than a bounded integer draw: it carries about `6e-15`
    of relative bias and is an order of magnitude cheaper, and the bias is far inside anything this
    project measures.
    """
    n = deck.shape[0]
    for i in range(count):
        j = i + np.int64(np.random.random() * (n - i))
        deck[i], deck[j] = deck[j], deck[i]


@njit(cache=True)
def deal(deck, dealt, hands):
    """
    Fill `hands[0]` and `hands[1]` with `dealt` cards each, and return the starter.

    `hands[0]` is the pone and `hands[1]` the dealer, matching `seats.SEAT_SLOTS`. The caller owns
    the deck and the hands, so a sampler reuses them and allocates nothing per deal.
    """
    shuffle(deck, 2 * dealt + 1)
    for i in range(dealt):
        hands[0, i] = deck[i]
        hands[1, i] = deck[dealt + i]
    return deck[2 * dealt]
