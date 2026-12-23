"""
Drawing from a distribution, compiled (DESIGN.md §6.6, §9.2 of version_5).

Nothing here knows what a card is. These are the sampling rules -- inverse transform over a
cumulative, and a softmax over scores -- and they are separate from `deck` because the consumers
are: a served bot samples its own actions and never deals, while the oracle deals and never samples
a policy.

**The sampling rule and the entropy source are different things.** The `_at` forms take the uniform
handed in, so a caller that owns its own stream uses the same implementation rather than rewriting
the search. Every bot gets its own stochastic stream -- two bots at a table draw independently, and
a served policy reaching for the dealer's generator would be sharing it.

**`seed` owns the generator this module and `deck` both draw from.** numba keeps its own generator,
separate from numpy's, and it is thread-local: a parallel sweep seeds each worker and gets
independent streams, and `seed` is compiled because seeding from Python would set the wrong
generator entirely. `deck` draws from this same stream without importing anything here, so a caller
that seeds and then deals is relying on a connection no import shows.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def seed(value):
    """Seed the thread-local generator this module and `deck` draw from."""
    np.random.seed(value)


@njit(cache=True, inline='always')
def draw_at(cdf, n, got):
    """
    The inverse-transform search alone, with the uniform `got` handed in.

    `got` is a plain uniform in `[0, 1)`, scaled by `cdf[n - 1]` here, so cumulative weights
    normalise themselves and a caller need not. Binary search rather than a scan, because a policy
    over a few hundred actions is asked this in an inner loop.

    **The comparison is strict, which is what skips an outcome of zero mass.** Searching for the
    first `cdf[i] >= want` returns index zero whenever `want` is zero -- and `want` is zero whenever
    the uniform is -- so a zero-weight first action gets drawn. Searching for the first
    `cdf[i] > want` cannot, and `got < 1` guarantees such an index exists.
    """
    want = got * cdf[n - 1]
    low, high = 0, n - 1
    while low < high:
        middle = (low + high) // 2
        if cdf[middle] <= want:
            low = middle + 1
        else:
            high = middle
    return low


@njit(cache=True, inline='always')
def draw(cdf, n):
    """`draw_at` against this module's own stream."""
    return draw_at(cdf, n, np.random.random())


@njit(cache=True)
def draw_counts(cdf, n, draws, out):
    """How many of each outcome `draws` draws produced, without materialising the batch."""
    for i in range(n):
        out[i] = 0
    for _ in range(draws):
        out[draw(cdf, n)] += 1


@njit(cache=True, inline='always')
def softmax_into(values, n, temperature, out):
    """
    The softmax of `values[:n]` at `temperature`, accumulated into `out` as a cumulative.

    **Shifted by the maximum before exponentiating**, which costs one pass and is the difference
    between a stable answer and an overflow on a large score. At zero temperature it degenerates to
    the argmax, which is what a served policy wants and what a sampler asks for when it stops
    exploring.
    """
    best = values[0]
    for i in range(1, n):
        if values[i] > best:
            best = values[i]
    running = 0.0
    if temperature <= 0.0:
        for i in range(n):
            running += 1.0 if values[i] == best else 0.0
            out[i] = running
        return
    for i in range(n):
        running += np.exp((values[i] - best) / temperature)
        out[i] = running


@njit(cache=True, inline='always')
def draw_softmax_at(values, n, temperature, scratch, got):
    """An index drawn from the softmax of `values[:n]`, with the uniform handed in."""
    softmax_into(values, n, temperature, scratch)
    return draw_at(scratch, n, got)


@njit(cache=True, inline='always')
def draw_softmax(values, n, temperature, scratch):
    """`draw_softmax_at` against this module's own stream."""
    return draw_softmax_at(values, n, temperature, scratch, np.random.random())
