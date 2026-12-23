"""
Dealing, readable (DESIGN.md §3.1, §6.5).

`jit/deck.py` is the implementation and this converts and calls it, exactly as `rules/play.py`
stands to `jit/play.py`. **If a rule or a draw appears to be stated here, that is a bug** -- a
readable dealer beside the compiled one would let the oracle sample a different game from the one
the solver trains on, and nothing downstream would report it.

**Separate from `cards.py` for the reason `jit/` splits the same two.** Dealing needs an entropy
source and per-card arithmetic does not, so folding them together would hand that dependency to
every caller of `render`.

**The stream is numba's, thread-local, and seeded through here.** `seed` is compiled on the far
side precisely because seeding from Python sets numpy's generator and not the one the kernel draws
from. Being thread-local, it is also the whole thread's: a caller seeds, then deals the hands it
wants in order, and two sequences that interleave on one thread are one sequence.

**It allocates per deal, where the kernel does not.** A sampler reuses one deck and one pair of
hands across millions of deals and this hands back tuples instead. That is the right trade here
and the wrong one there, which is why both exist.
"""
import numpy as np

from version_6.src.jit import deck as kernel
from version_6.src.jit import sampling
from version_6.src.rules.hand import Deal
from version_6.src.rules.size import Size


def seed(value: int) -> None:
    """Seed the stream every deal draws from, and nothing else."""
    sampling.seed(value)


def deal(size: Size) -> tuple:
    """
    One deal, as the `Deal` a hand opens with and the starter to cut.

    The starter comes off the same deck in the same draw, so it cannot be a card either seat holds
    -- which `rules/hand.py` checks anyway, against the possibility that it came from elsewhere.
    """
    hands = np.zeros((2, size.dealt), dtype=np.int64)
    cards = kernel.fresh(size)
    starter = int(kernel.deal(cards, size.dealt, hands))
    return Deal(tuple(int(one) for one in hands[0]),
                tuple(int(one) for one in hands[1])), starter
