"""
§9.9's pegging chain: play that prices a lay rather than ranking it by rank.

**The chain exists because §9.8's grid has a chain down one side and a gap down the other.**
`p-high` lays the highest-ranked legal card, which is not a cribbage heuristic at all, so the play
axis measured "play high" and then everything else at once. These rungs each add one term to what
the choice sees, so the gap between consecutive rungs is that term's worth -- the same shape the
six discards already have.

    value(lay) = award(lay) - E[their best reply] + E[my best answer to it] + the closing terms

**Every named heuristic falls out of the middle two terms rather than being written down.**
Pricing the reply over the ranks still unseen gives "do not lead a five" (0.745 points against
0.118 for an ace through a four), "do not leave the count at five or twenty-one", and "do not lay
into a run". Pricing the answer gives "lead a three holding a two", "lead a seven holding a six or
a nine", and leading into a pair you hold. None of those is a rule here; they are consequences.

**What the deck prior cannot reach is a rung of its own.** A ten and a king are identical to a
deck prior -- both worth ten, both four in fifty-two, and no run lands on a two-card series -- and
are not equally safe, because what the opponent holds is what survived their discard. `p-read`
weights the same expectation by the opponent's *keeps*, which prices a king lead 0.143 points
cheaper than a ten against the pone and nothing at all against the dealer.

**Nothing here restates the award rule.** Every value comes from `jit.play.award_for` and
`jit.play.limit_points`, the same primitives `jit.play.lay` calls after it mutates (§6.5). The go
is deliberately absent from them: whether a series closes on a go reads the opponent's holding,
which §6.1 forbids, so `closing` *estimates* it from `opponent_cards` and the prior and is named
an estimate.
"""
from __future__ import annotations

import numpy as np

from version_5.src.jit import dealing
from version_5.src.jit import play as kernel
from version_5.src.jit.cards import value_of
from version_5.src.rules.seats import slot_of
from version_5.src.rules.size import STANDARD, Size

#: the terms a rung may switch on, in the order §9.9's chain adds them
AWARD, REPLY, ANSWER, CLOSING = 'award', 'reply', 'answer', 'closing'

#: §9.9's chain, weakest first: the rung's name, the terms it sees, and whether its reply term
#: reads the opponent's keeps rather than the deck.
#:
#: **Cumulative, and the flag is here so that it stays that way.** A link is worth what it adds,
#: so every rung above `p-read` keeps the keeps -- when the prior lived outside this table, one
#: rung read it and the next silently dropped it, which made `p-read -> p-setup` measure "lose the
#: keeps, gain the answer term" and come out *negative*. Nothing looked wrong: the rungs ordered,
#: the fit converged, and the link had the wrong sign for a reason no ordering could show.
CHAIN = (('p-greedy', (AWARD,), False),
         ('p-safe', (AWARD, REPLY), False),
         ('p-read', (AWARD, REPLY), True),
         ('p-setup', (AWARD, REPLY, ANSWER), True),
         ('p-endgame', (AWARD, REPLY, ANSWER, CLOSING), True))

#: What holding a card worth four or less back for the end of a series is worth.
#:
#: **Set from the structure and not fit against the ladder** (§9.9). A low card left in hand is
#: what takes a go or makes thirty-one exactly; a go is one point and reaching it needs both the
#: card and the position, so a fraction of a point is the honest scale. Tuning this against the
#: field would make the ladder a fit rather than a measurement.
KEEP_LOW = 0.15

#: the largest count a card may be worth and still be one worth keeping back
LOW_ENOUGH = 4


def unseen(state) -> np.ndarray:
    """
    How many of each rank the acting seat cannot account for. `(ranks,)`.

    Everything subtracted here is something this seat is entitled to know: its own hand, its own
    half of the crib, the starter, and every card either seat has laid. The remainder is where the
    opponent's hand came from, which is what makes a prior over it legitimate rather than a peek.
    """
    size = state.size
    out = np.full(size.ranks, float(size.suits))
    seen = list(state.held) + list(state.thrown) + list(state.played)
    if state.starter is not None:
        seen.append(state.starter)
    for card in seen:
        out[card // size.suits] -= 1.0
    if out.min() < 0:
        raise ValueError(f'more cards accounted for than the deck holds: {out.tolist()}')
    return out


def deck_prior(state) -> np.ndarray:
    """P(a card the opponent holds is of each rank), over what this seat cannot account for."""
    left = unseen(state)
    got = left.sum()
    return left / got if got > 0 else np.full(state.size.ranks, 1.0 / state.size.ranks)


def keep_prior(state, keeps: np.ndarray) -> np.ndarray:
    """
    The deck prior reweighted by how often each rank survives the opponent's discard (§9.9).

    **The opponent's row, not this seat's.** `keeps` is indexed by the seat whose keeps they are,
    and the pone and the dealer keep very differently -- the pone keeps a ten at 1.7x the rate it
    keeps a king while the dealer, throwing into its own crib, keeps almost evenly. Reading its own
    row would price the lead against its own habits, which is a different policy that would still
    rate somewhere plausible.

    Reweighting and renormalising is the *cheap* conditioning: it carries which ranks a discard
    keeps without carrying which combinations it keeps them in. Conditioning exactly is the
    blocker problem `Crib.begin` solves for throws, and it is not what a heuristic rung is for.
    """
    row = np.asarray(keeps, dtype=np.float64)
    if row.ndim > 1:
        row = row[slot_of(state.seat.other)]
    got = deck_prior(state) * row
    total = got.sum()
    return got / total if total > 0 else deck_prior(state)


def holds(prior: np.ndarray, cards: int) -> np.ndarray:
    """
    P(the opponent holds at least one of each rank), as `cards` independent draws from `prior`.

    **Independent is an approximation and the reason this is a heuristic.** A hand of four is drawn
    without replacement and its ranks are correlated through the discard that produced it; treating
    them as independent overstates how often two scoring ranks are held together, which makes the
    reply term slightly pessimistic. Stated rather than hidden, because a rung named for a
    heuristic may approximate and a rung named for a solve may not.
    """
    return 1.0 - (1.0 - prior) ** max(cards, 0)


class Pegger:
    """
    One rung of §9.9's chain: the terms in `uses` decide which rung it is.

    Holds its own scratch, because `choose` is called once per lay and a rung rated over a million
    pairs allocates nothing it can help allocating.
    """

    __slots__ = ('size', 'uses', 'keeps', 'temperature', 'name',
                 '_rules', '_series', '_awards', '_scratch', '_rng')

    def __init__(self, size: Size = STANDARD, uses=(AWARD,), keeps: np.ndarray | None = None,
                 seed: int | None = None, temperature: float = 0.0, name: str = ''):
        self.size = size
        self.uses = frozenset(uses)
        self.keeps = None if keeps is None else np.asarray(keeps, dtype=np.float64)
        self.temperature = float(temperature)
        self.name = name
        self._rules = kernel.rules_of(size)
        self._series = np.zeros(2 * size.kept + 2, dtype=np.int64)
        self._awards = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
        self._scratch = np.zeros(size.kept, dtype=np.float64)
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None) -> 'Pegger':
        self._rng = np.random.default_rng(seed)
        return self

    # --- the one scorer, which is the kernel's ---------------------------------------------------

    def _awarded(self, series_n: int, total: int, rank: int) -> float:
        """
        What laying `rank` awards, given `_series` already holds it at `series_n - 1`.

        Through `jit.play.award_for` and `jit.play.limit_points` -- §6.5's one implementation, the
        same two `jit.play.lay` calls once it has mutated. The go is not here because a policy may
        not ask whether one closed the series (§6.1); `_closing` estimates it instead.
        """
        got = kernel.award_for(self._series, series_n, total, rank, self._rules, self._awards)
        return float(self._awards[:got, kernel.POINTS].sum()) \
            + float(kernel.limit_points(total, self._rules))

    # --- the terms ------------------------------------------------------------------------------

    def _replies(self, series_n: int, total: int, prior: np.ndarray, cards: int):
        """
        Every reply the opponent could make, as `(rank, award, P(they hold it))`, best first.

        Sorted by what it pays because the walk in `_reply` needs the order: a seat takes its best
        reply, so the chance a weaker one is played is the chance every better one is absent.
        """
        size, limit = self.size, self.size.limit
        chance = holds(prior, cards)
        out = []
        for rank in range(size.ranks):
            after = total + value_of(rank, size.court)
            if after > limit or chance[rank] <= 0.0:
                continue
            self._series[series_n] = rank
            out.append((rank, self._awarded(series_n + 1, after, rank), float(chance[rank])))
        out.sort(key=lambda one: -one[1])
        return out

    def _reply(self, series_n: int, total: int, prior: np.ndarray, cards: int) -> tuple:
        """
        `(E[their best reply], the replies with the chance each is the one played)`.

        The walk down `_replies` is what turns "which ranks score" into "which rank gets played":
        the best scoring reply is played whenever it is held, the next whenever it is held and the
        best is not, and so on. The leftover mass is every reply scoring nothing.
        """
        got = self._replies(series_n, total, prior, cards)
        expected, left, weighted = 0.0, 1.0, []
        for rank, award, chance in got:
            weighted.append((rank, award, left * chance))
            expected += left * chance * award
            left *= 1.0 - chance
        return expected, weighted, left

    def _answer(self, series_n: int, total: int, rest, weighted) -> float:
        """
        E[the best this seat can score *after* their reply], which is the term that sets traps.

        This is where "lead a three holding a two" and "lead a seven holding a six or a nine" come
        from: both are hands where the opponent's likeliest reply leaves a card in hand that scores
        on it. Nothing names either pattern; they are what maximising over the remaining hand finds.
        """
        size, limit = self.size, self.size.limit
        out = 0.0
        for rank, _, chance in weighted:
            if chance <= 0.0:
                continue
            after = total + value_of(rank, size.court)
            self._series[series_n] = rank
            best = 0.0
            for card in rest:
                mine = card // size.suits
                landed = after + value_of(mine, size.court)
                if landed > limit:
                    continue
                self._series[series_n + 1] = mine
                best = max(best, self._awarded(series_n + 2, landed, mine))
            out += chance * best
        return out

    def _closing(self, total: int, prior: np.ndarray, cards: int, rest) -> float:
        """
        The two things two plies cannot see: the go, and a low card held back for it.

        The go is an **estimate** and says so -- whether one closes the series reads the opponent's
        holding (§6.1), so what is priced here is the chance they cannot play onto this count,
        which is what "make the total close to thirty-one" means when it is written down.
        """
        size = self.size
        stuck = 1.0
        chance = holds(prior, cards)
        for rank in range(size.ranks):
            if total + value_of(rank, size.court) <= size.limit:
                stuck *= 1.0 - float(chance[rank])
        got = kernel.PER_GO * stuck
        if any(value_of(card // size.suits, size.court) <= LOW_ENOUGH for card in rest):
            got += KEEP_LOW
        return got

    # --- what a driver asks for -------------------------------------------------------------------

    def choose(self, state) -> int:
        """
        The card this rung lays. Deterministic at temperature zero; `draw_softmax_at` above it.

        Sampled through the same rule `Bot._pick` uses rather than a second copy of it: §9.1 says
        how a policy is served is part of the policy, so a serving grid that moved one rung's cards
        and not another's would be measuring two different things (§6.6).
        """
        legal = state.legal
        if len(legal) <= 1:
            return int(legal[0])

        size = state.size
        prior = keep_prior(state, self.keeps) if self.keeps is not None else deck_prior(state)
        depth = len(state.laid)
        for at, one in enumerate(state.laid):
            self._series[at] = one

        values = np.zeros(len(legal), dtype=np.float64)
        for at, card in enumerate(legal):
            rank = card // size.suits
            total = state.total + value_of(rank, size.court)
            self._series[depth] = rank
            got = self._awarded(depth + 1, total, rank) if AWARD in self.uses else 0.0

            if REPLY in self.uses or ANSWER in self.uses or CLOSING in self.uses:
                expected, weighted, _ = self._reply(depth + 1, total, prior,
                                                    state.opponent_cards)
                if REPLY in self.uses:
                    got -= expected
                if ANSWER in self.uses or CLOSING in self.uses:
                    rest = [one for one in state.held if one != card]
                    if ANSWER in self.uses:
                        got += self._answer(depth + 1, total, rest, weighted)
                    if CLOSING in self.uses:
                        got += self._closing(total, prior, state.opponent_cards, rest)
            values[at] = got

        scratch = np.zeros(values.shape[0], dtype=np.float64)
        at = int(dealing.draw_softmax_at(values, values.shape[0], self.temperature, scratch,
                                         self._rng.random()))
        return int(legal[at])

    def __repr__(self) -> str:
        got = ', '.join(one for one in (AWARD, REPLY, ANSWER, CLOSING) if one in self.uses)
        return f'<{self.name or "pegger"}: {got or "nothing"}' \
               f'{", keeps" if self.keeps is not None else ""}>'
