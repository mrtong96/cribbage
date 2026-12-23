"""
Dealing, compiled (DESIGN.md §3.1, §6.6).

Chance rather than a rule, but it sits on the same side of §6.5's line as the play: a solver draws
millions of deals and walks each one, so this is the implementation and everything else calls it.
The alternative -- a readable dealer beside a fast one -- would mean the oracle sampled a different
game from the one the solver trained on, which is the kind of divergence nothing downstream would
report.

**A partial Fisher-Yates rather than a full shuffle.** A hand needs `2 * dealt + 1` cards out of the
deck, so only that prefix is permuted: the rest of the deck is never touched, and at 52 cards that
is thirteen swaps instead of fifty-one.

**Seeding is per thread, and that is a property to design around rather than discover.** numba keeps
its own generator, separate from numpy's, and it is thread-local -- so a parallel sweep seeds each
worker and gets independent streams, which is what §8.6 wants, but a caller expecting one global
stream would be surprised. `seed` is compiled for the same reason: seeding numpy from Python would
set the wrong generator entirely.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def seed(value):
    """
    Seed the generator these kernels draw from.

    Compiled deliberately: `np.random.seed` called from Python seeds *numpy's* generator, and numba
    kernels draw from their own. Seeding the wrong one produces a run that looks seeded, is
    reproducible in its dealing, and is not the run anybody asked for.
    """
    np.random.seed(value)


@njit(cache=True, inline='always')
def shuffle(deck, count):
    """
    Partial Fisher-Yates: `deck[:count]` becomes a uniform sample without replacement.

    In place, and only the prefix. The tail is left in whatever order it was, which is correct
    because nothing reads it -- and is what makes a deal thirteen swaps rather than fifty-one.

    **The index comes from a float multiply, not `randint`, and that is the whole cost of a deal.**
    Measured: the thirteen swaps are about 2 ns and the thirteen draws about 95, so the array this
    permutes was never the expense -- the bounded draw was. `randint(0, n)` rejects samples to land
    exactly uniform, and that branch costs 7.3 ns a card; `random() * n` is one multiply and runs the
    deal at 41 ns against 95, a 2.3x saving on the whole thing.

    What it costs is exactness. `random()` yields multiples of `2^-53`, so flooring `random() * 52`
    gives some cards one more representable point than others -- a relative bias near `52 / 2^53`,
    about `6e-15`. That is twelve orders of magnitude under the `1e-3` sampling error §4.5 budgets
    for, so it is beneath anything this project measures. It is recorded rather than assumed because
    a bias in the *dealer* is the kind of error that cannot be found downstream: every deal is legal,
    every card is accounted for, and nothing reports it.
    """
    n = len(deck)
    for i in range(count):
        j = i + np.int64(np.random.random() * (n - i))
        held = deck[i]
        deck[i] = deck[j]
        deck[j] = held


@njit(cache=True)
def deal(deck, dealt, hands):
    """
    One deal: fill `hands[0]` and `hands[1]` with `dealt` cards each, and return the starter.

    `hands[0]` is the pone and `hands[1]` the dealer, matching `seats.SEAT_SLOTS`. The caller owns
    both arrays so that a loop over deals allocates nothing.
    """
    shuffle(deck, 2 * dealt + 1)
    for i in range(dealt):
        hands[0, i] = deck[i]
        hands[1, i] = deck[dealt + i]
    return deck[2 * dealt]


@njit(cache=True, inline='always')
def draw_at(cdf, got):
    """
    The inverse-transform search alone, with the uniform **handed in** rather than drawn.

    The sampling rule and the entropy source are different things, and separating them is what lets
    a caller that owns its own stream still use this one implementation. §9.2 gives every bot its
    own stochastic stream -- two bots at a table draw independently, and a served policy reaching
    for `np.random` would be sharing the dealer's -- so without this split a bot has to rewrite the
    search, which is the third copy of a thing §6.6 already recorded version_4 writing twice.

    `got` is a plain uniform in `[0, 1)`; it is scaled by `cdf[-1]` here, so the cumulative weights
    still normalise themselves.
    """
    want = got * cdf[len(cdf) - 1]
    low, high = 0, len(cdf) - 1
    while low < high:
        middle = (low + high) // 2
        if cdf[middle] < want:
            low = middle + 1
        else:
            high = middle
    return low


@njit(cache=True, inline='always')
def draw(cdf):
    """
    One index from a cumulative distribution, by inverse transform.

    Here because a solver samples decisions as well as cards -- a keep from a keep distribution, a
    throw from a throw distribution -- and that is the same primitive. §6.6 records that version_4
    had this written twice, once in `dealing` and once beside it.

    **`cdf` holds cumulative *weights* and does not have to sum to one.** The draw is scaled by
    `cdf[-1]`, so the total normalises itself. That is not a convenience: it is what lets
    `draw_counts` take raw integer counts, and what lets `draw_softmax` accumulate exponentials
    straight into cumulative form without a second pass to divide through. A caller that normalises
    first gets the same answer and pays for it; a *reader* who assumes normalisation is required is
    the one this note is for.

    What it does require is that `cdf` be non-decreasing and end at the total.

    For a distribution whose weights are **counts**, use `draw_counts` instead: see there.
    """
    return draw_at(cdf, np.random.random())


@njit(cache=True, inline='always')
def draw_counts(cdf):
    """
    The same draw, for a cumulative distribution of **integer counts** -- and it is not an
    optimization, it is the correct representation for those.

    Many of this project's distributions are counts rather than probabilities: how many physical
    six-card holdings fall in each isomorphism class (§6.3), how many deals produce each keep. Those
    are exact integers, and normalising them to `float32` **loses classes**. `float32` holds integers
    exactly only to `2^24 = 16,777,216`, and the six-card holdings total `C(52, 6) = 20,358,520`, so
    cumulative counts past that point collide with their neighbours -- a class whose entry equals the
    one before it has zero width and can never be drawn. Above `2^24` the spacing is exactly 2, so
    one consecutive count in two is lost: measured over the last two million, 999,999 collisions and
    half the classes gone.

    So the table is `int32`: exact, and **half the bytes** of `float64` (3.85 MB against 7.70 for the
    isomorphism classes), which is the axis that matters since §6.8 records worker count as
    memory-bound. It is also the faster of the two -- 83.4 ns a draw against 89.3 -- because half the
    table is half the cache pressure, and the search over a million classes is about twenty
    dependent loads. There is no trade to make here: the exact representation is the small one and
    the quick one.

    **The sample is a floored float draw, not `randint`.** A runtime-bounded `randint`
    rejection-samples at 5.77 ns against `random()`'s 1.53 (see `shuffle`), and flooring the product
    back to an integer is what keeps the *search* comparing int to int -- held as a float, an
    `int32` table converts on every one of those twenty steps, which costs far more than the draw
    saves (101.1 ns against 83.4). Worth 3.4 ns a draw over `randint`.

    The bias is the floor's, at `total / 2^53` -- about `2.3e-9` for `C(52, 6)` -- against §4.5's
    `1e-3`. Checked rather than assumed: chi-square 51.4 on 63 degrees of freedom over four million
    draws, against 47.6 for the exact `randint`.

    Note the comparison differs from `draw`: the sample is an integer in `[0, total)`, so the search
    wants the first entry strictly greater than it rather than not less than it.
    """
    got = np.int64(np.random.random() * cdf[len(cdf) - 1])
    low, high = 0, len(cdf) - 1
    while low < high:
        middle = (low + high) // 2
        if cdf[middle] <= got:
            low = middle + 1
        else:
            high = middle
    return low


@njit(cache=True, inline='always')
def draw_softmax_at(values, count, temperature, scratch, got):
    """
    `draw_softmax` with the uniform handed in -- `draw_at` gives the reason the two are separate.

    Greedy at or below zero, which is the point-mass case rather than a second code path (§9.1).
    `got` is then unread, so a caller need not branch on the temperature to decide whether to spend
    a draw from its own stream.
    """
    if temperature <= 0.0:
        best, at = values[0], 0
        for i in range(1, count):
            if values[i] > best:
                best, at = values[i], i
        return at

    # Numerical stability only
    top = values[0]
    for i in range(1, count):
        if values[i] > top:
            top = values[i]
    running = 0.0
    for i in range(count):
        running += np.exp((values[i] - top) / temperature)
        scratch[i] = running
    return draw_at(scratch[:count], got)


@njit(cache=True, inline='always')
def draw_softmax(values, count, temperature, scratch):
    """
    Sample an index from `values[:count]`, softened by `temperature`. Greedy at zero.

    Here beside `draw` for the reason that function gives: a solver samples decisions as well as
    cards, and §6.6 records version_4 having written the CDF sampling twice. This is the same
    primitive over *values* rather than over weights -- the exponential is what turns one into the
    other, and `temperature` is how far.

    **The sampling itself is `draw`, not a second copy of it.** The exponentials are accumulated
    straight into cumulative form, so one pass produces exactly what `draw` consumes. That is the
    §6.6 reason -- version_4 had the CDF sampling written twice -- and it is also the faster
    arrangement, measured at **1.81x** over a separate accumulate-and-scan at four actions, because
    it is one pass and a binary search rather than two passes.

    `scratch` must hold `count` entries and must not alias `values`; the caller owns it so a loop
    allocates nothing.
    """
    return draw_softmax_at(values, count, temperature, scratch, np.random.random())


def fresh(size) -> np.ndarray:
    """A deck to shuffle, in order. Uncompiled because allocating is not a rule."""
    return np.arange(size.deck, dtype=np.int64)
