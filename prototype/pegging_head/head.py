"""
Solving plies one and two for expected pegging points, with the tail frozen.

The head is a two-decision game and nothing more: the pone leads, the dealer answers having seen the
lead, and everything after that is read out of `table.py`. That is small enough to solve properly —
**1,820 pone information sets and about 23,660 dealer ones** — which is the whole reason to start
here. v3's opening solve covered 445 sets of a 35,308-set window and the gain did not survive to
held-out hands (§6.9.2); a window this size can be solved outright, so generalisation never enters.

**Regret matching, vector form.** Every holding sits at the same public node, so one pass updates
every information set. The chance node is the joint over the two keeps, carried in full rather than
factorised -- 1,820 x 1,820 is thirteen megabytes, and the two hands are *not* independent, since a
card in one is not in the other. The pass itself runs in the 455-hand space rather than the
1,820-keep one; `layout` explains the bijection that makes that exact rather than an approximation.

**Exploitability is a sum that must reach zero.** The game is zero sum in the pegging differential,
so at equilibrium the pone's best response and the dealer's best response cancel exactly. Anything
above zero is what is still on the table, and it needs no reference value to read — the same shape
of measure §11.2.2 uses on the ladder.

The lead can never score: one card cannot pair, cannot run, and cannot reach fifteen from zero.
Only the response scores inside the head.
"""
from __future__ import annotations

import time

import numpy as np

from prototype.endgame import priors
from prototype.pegging_head import table, tail
from version_4.src.pegging.exploit import availability
from version_4.src.rules.cards import RANKS

NUM_RANKS = len(RANKS)
PONE, DEALER = 0, 1


def joint(floor: float = 1e-12) -> np.ndarray:
    """
    `J[pone keep, dealer keep]` — how often the deal puts these two holdings opposite each other.

    Not a product of marginals. `availability` grades what one hand removes from the other the same
    way `priors.belief` does, which is the correction §7.4 records as having been got wrong once by
    masking instead of reweighting.
    """
    keeps = priors.keep_ranks()
    marginal = priors.marginal().sum(axis=2)
    out = np.zeros((len(keeps), len(keeps)))
    for i, mine in enumerate(keeps):
        share = marginal[PONE][i]
        if share <= floor:
            continue
        for j, theirs in enumerate(keeps):
            room = availability(mine, theirs, 4)
            if room > 0.0:
                out[i, j] = share * marginal[DEALER][j] * room
    return out / out.sum()


def layout():
    """
    Where each keep's actions live: the ranks it can lead, and what it holds afterwards.

    Returns `(mask, remainder, slot)`. `mask[keep, rank]` says the keep contains that rank;
    `remainder` maps `(keep, rank)` to the row of `table.py` for what is left; `slot[rank]` is the
    inverse -- the keep that a three-card hand plus that rank makes.

    **The inverse is a bijection, and that is what makes the solve cheap.** A four-card multiset
    containing a given rank is a three-card multiset with that rank added, so exactly 455 of the
    1,820 keeps can lead any particular rank, and they line up one for one with the 455 rows of the
    tail table. The payoff block for a public sequence is therefore `values[lead, response]` itself
    -- 455 x 455 -- rather than a 1,820 x 1,820 gather out of it. That is 53 times less arithmetic
    per slice and, at 169 slices held at once, the difference between 280 MB and 4.5 GB.
    """
    keeps = priors.keep_ranks()
    hands, index = table.three_card_hands()
    mask = np.zeros((len(keeps), NUM_RANKS), dtype=bool)
    remainder = np.full((len(keeps), NUM_RANKS), -1, dtype=np.int32)
    slot = np.full((NUM_RANKS, len(hands)), -1, dtype=np.int32)
    for k, keep in enumerate(keeps):
        for rank in set(keep):
            mask[k, rank] = True
            remainder[k, rank] = index[tuple(sorted(tail.drop(keep, rank)))]
            slot[rank, remainder[k, rank]] = k
    assert (slot >= 0).all(), 'every three-card hand plus a rank must name a keep'
    return mask, remainder, slot


class Head:
    """Regrets and averaged strategies for the two decisions in the head."""

    def __init__(self, values: np.ndarray, weights: np.ndarray, mask, remainder, slot):
        # NaN marks a cell the deal cannot reach. Those carry no weight -- the joint is zero
        # wherever eight cards do not fit -- but a NaN would poison the sums around them, so they
        # are flattened once here rather than guarded against in every inner loop.
        self.values = np.nan_to_num(values, nan=0.0).astype(np.float64)
        self.weights = weights
        self.mask = mask
        self.remainder = remainder
        self.slot = slot
        keeps = mask.shape[0]
        self.lead_regret = np.zeros((keeps, NUM_RANKS))
        self.lead_total = np.zeros((keeps, NUM_RANKS))
        self.answer_regret = np.zeros((keeps, NUM_RANKS, NUM_RANKS))
        self.answer_total = np.zeros((keeps, NUM_RANKS, NUM_RANKS))
        self.cached: dict[tuple[int, int], np.ndarray] = {}

    @staticmethod
    def _match(regret, legal):
        """Positive regret in proportion; uniform over legal actions where there is none yet."""
        positive = np.where(legal, np.maximum(regret, 0.0), 0.0)
        total = positive.sum(axis=-1, keepdims=True)
        spread = np.where(legal, 1.0, 0.0)
        spread = spread / np.maximum(spread.sum(axis=-1, keepdims=True), 1)
        return np.where(total > 0, positive / np.maximum(total, 1e-300), spread)

    def strategies(self):
        """`(lead, answer)` under the current regrets."""
        lead = self._match(self.lead_regret, self.mask)
        answer = self._match(self.answer_regret, self.mask[:, None, :])
        return lead, answer

    def pair(self, lead: int, response: int):
        """
        `(chance, payoff)` for one public sequence, both 455 x 455 over three-card hands.

        Row `a` is the pone holding hand `a` after leading `lead`; column `b` is the dealer holding
        `b` after answering `response`. `slot` says which keep that was, and `layout` explains why
        no gather out of the value table is needed.

        The response's points go to the dealer, so they come off the pone's side. The lead scores
        nothing: one card cannot pair, cannot run, and cannot reach fifteen from zero.
        """
        got = self.cached.get((lead, response))
        if got is None:
            chance = self.weights[np.ix_(self.slot[lead], self.slot[response])]
            payoff = self.values[lead, response] - tail.lay_points((lead,), response)
            got = (chance, payoff)
            self.cached[(lead, response)] = got
        return got


def iterate(head: Head) -> float:
    """One regret-matching pass over both decisions. Returns the current value to the pone."""
    lead, answer = head.strategies()
    keeps = head.mask.shape[0]

    lead_value = np.zeros((keeps, NUM_RANKS))
    answer_value = np.zeros((keeps, NUM_RANKS, NUM_RANKS))

    for first in range(NUM_RANKS):
        here = head.slot[first]
        leading = lead[here, first]                        # [455]
        for second in range(NUM_RANKS):
            there = head.slot[second]
            chance, payoff = head.pair(first, second)

            # the dealer's side: what answering `second` is worth, against the pone's reach
            reaching = chance * leading[:, None]
            answer_value[there, first, second] = -(reaching * payoff).sum(axis=0)
            # the pone's side: weighted by how often the dealer answers this way
            share = answer[there, first, second]
            lead_value[here, first] += (chance * payoff * share[None, :]).sum(axis=1)

    # regrets, counterfactually weighted by how often each holding is dealt at all
    pone_mass = head.weights.sum(axis=1, keepdims=True)
    dealer_mass = head.weights.sum(axis=0)
    played = (lead * lead_value).sum(axis=1, keepdims=True)
    head.lead_regret += np.where(head.mask, lead_value - played, 0.0)
    head.lead_total += pone_mass * lead

    chosen = (answer * answer_value).sum(axis=2, keepdims=True)
    head.answer_regret += np.where(head.mask[:, None, :], answer_value - chosen, 0.0)
    head.answer_total += dealer_mass[:, None, None] * answer

    return float(played.sum())          # the joint is already inside `lead_value`


def averaged(head: Head):
    """The average strategies, which are what converge — the current iterate does not."""
    def norm(total, legal):
        share = total.sum(axis=-1, keepdims=True)
        flat = np.where(legal, 1.0, 0.0)
        flat = flat / np.maximum(flat.sum(axis=-1, keepdims=True), 1)
        return np.where(share > 0, total / np.maximum(share, 1e-300), flat)

    return norm(head.lead_total, head.mask), norm(head.answer_total, head.mask[:, None, :])


def exploitability(head: Head, lead, answer) -> tuple[float, float]:
    """
    `(pone gain, dealer gain)` in pegging points per hand from deviating against the other side.

    Zero sum, so at equilibrium these cancel and the sum is zero. Their sum is the gap, and it is
    reported instead of a single seat's number because either seat alone says nothing about how far
    the pair is from equilibrium.

    Both quantities already carry the reach of the information set they belong to -- the joint is
    folded into the payoff sums -- so the totals are per hand and directly comparable to `delta`.
    """
    keeps = head.mask.shape[0]
    best_pone = np.full((keeps, NUM_RANKS), -np.inf)
    best_dealer = np.full((keeps, NUM_RANKS, NUM_RANKS), -np.inf)
    column = np.zeros((keeps, NUM_RANKS))

    for first in range(NUM_RANKS):
        here = head.slot[first]
        leading = lead[here, first]
        for second in range(NUM_RANKS):
            there = head.slot[second]
            chance, payoff = head.pair(first, second)
            reaching = chance * leading[:, None]
            best_dealer[there, first, second] = -(reaching * payoff).sum(axis=0)
            share = answer[there, first, second]
            column[here, first] += (chance * payoff * share[None, :]).sum(axis=1)
        best_pone[:, first] = np.where(head.mask[:, first], column[:, first], -np.inf)

    played_pone = (lead * np.where(np.isfinite(best_pone), best_pone, 0.0)).sum(axis=1)
    gain_pone = float((best_pone.max(axis=1) - played_pone).sum())

    played_dealer = (answer * np.where(np.isfinite(best_dealer), best_dealer, 0.0)).sum(axis=2)
    gain_dealer = float((best_dealer.max(axis=2) - played_dealer).sum())
    return gain_pone, gain_dealer


def run(iterations: int = 60, verbose: bool = True):
    values = table.load()
    weights = joint()
    head = Head(values, weights, *layout())

    started = time.perf_counter()
    for step in range(iterations):
        value = iterate(head)
        if verbose and (step + 1) % 10 == 0:
            lead, answer = averaged(head)
            gaps = exploitability(head, lead, answer)
            print(f'  {step + 1:>4} iterations  {time.perf_counter() - started:>6.0f}s  '
                  f'value to pone {value:+.4f}  gap {sum(gaps):+.4f}', flush=True)
    return head
