"""
What solving plies one and two is worth, measured against the model it would replace.

`delta_pegging` here is one number with a precise meaning: **how much either side gains by best
responding at plies 1-2 while everything from ply 3 stays `solved+pegging`.** It is the
exploitability of the frozen policy inside the head window, and it is the right shape of measure
because it needs no reference value to read -- zero means the frozen head is already optimal against
this tail, and anything above zero is what a head solve could take.

Three numbers come out, and they answer different questions:

* `frozen gap` -- the exploitability of `solved+pegging` in the head. This is `delta_pegging`.
* `solved gap` -- the exploitability left after the head solve. What the solver failed to close.
* `head gain` -- the game value moved by replacing the frozen head with the solved one, seat by
  seat. This is the part that would show up on the ladder, and it is smaller than `frozen gap`
  because a best response is not a strategy the opponent will let you keep playing.

Everything is an expectation over the belief priors. No line is ever valued with the opponent's hand
revealed: a clairvoyant number bounds nothing a real strategy could reach, so none is computed.

**One simplification is worth naming.** Keeps are rank multisets here, so the flush bit that
`kernel.pack` carries is always zero -- both in this file and in `table.py`, consistently. That
costs the frozen policy whatever it does differently when a flush is live at the lead, which is a
small share of hands and the same share for both sides being compared.
"""
from __future__ import annotations

import time

import numpy as np

from prototype.endgame import baseline, priors
from prototype.pegging_head import head as head_mod
from prototype.pegging_head import table
from version_4.src.rules.cards import RANKS

NUM_RANKS = len(RANKS)
PONE, DEALER = 0, 1
KEPT = 4


def frozen(mask: np.ndarray):
    """
    `solved+pegging` written into the head's two decision tables.

    The pone leads holding four against four; the dealer answers holding four against three with the
    lead on the table. Both read only their own key, which is what `action_weights` takes.
    """
    keeps = priors.keep_ranks()
    lead = np.zeros((len(keeps), NUM_RANKS))
    answer = np.zeros((len(keeps), NUM_RANKS, NUM_RANKS))

    for k, keep in enumerate(keeps):
        ranks, spread = baseline.action_weights(PONE, tuple(keep), (), 0, KEPT, 0, 0)
        for rank, chance in zip(ranks, spread):
            lead[k, rank] += chance
        for first in range(NUM_RANKS):
            ranks, spread = baseline.action_weights(
                DEALER, tuple(keep), (first,), table.tail.PIPS[first], KEPT - 1, 0, 0)
            for rank, chance in zip(ranks, spread):
                answer[k, first, rank] += chance

    # a keep that cannot play a rank must not carry weight on it
    lead = np.where(mask, lead, 0.0)
    answer = np.where(mask[:, None, :], answer, 0.0)
    lead /= np.maximum(lead.sum(axis=1, keepdims=True), 1e-300)
    answer /= np.maximum(answer.sum(axis=2, keepdims=True), 1e-300)
    return lead, answer


def value(head: head_mod.Head, lead, answer) -> float:
    """The pegging differential to the pone per hand, when the head plays `(lead, answer)`."""
    total = 0.0
    for first in range(NUM_RANKS):
        here = head.slot[first]
        leading = lead[here, first]
        for second in range(NUM_RANKS):
            chance, payoff = head.pair(first, second)
            share = answer[head.slot[second], first, second]
            total += float((chance * leading[:, None] * payoff * share[None, :]).sum())
    return total


def report(iterations: int = 200):
    values = table.load()
    weights = head_mod.joint()
    mask, remainder, slot = head_mod.layout()
    engine = head_mod.Head(values, weights, mask, remainder, slot)

    base_lead, base_answer = frozen(mask)
    base_value = value(engine, base_lead, base_answer)
    base_gap = head_mod.exploitability(engine, base_lead, base_answer)

    print('solved+pegging, valued inside the two-ply head\n')
    print(f'  value to the pone      {base_value:+.4f} points/hand')
    print(f'  pone can gain          {base_gap[0]:+.4f}')
    print(f'  dealer can gain        {base_gap[1]:+.4f}')
    print(f'  delta_pegging (1-2)    {sum(base_gap):+.4f} points/hand\n')

    started = time.perf_counter()
    for step in range(iterations):
        head_mod.iterate(engine)
        if (step + 1) % 25 == 0 or step == 0:
            lead, answer = head_mod.averaged(engine)
            gap = head_mod.exploitability(engine, lead, answer)
            print(f'  {step + 1:>4} iterations {time.perf_counter() - started:>6.0f}s   '
                  f'value {value(engine, lead, answer):+.4f}   gap {sum(gap):+.4f}', flush=True)

    lead, answer = head_mod.averaged(engine)
    solved_gap = head_mod.exploitability(engine, lead, answer)
    solved_value = value(engine, lead, answer)

    # what each seat's own solve buys against the frozen opponent -- the ladder-visible part
    pone_gain = value(engine, lead, base_answer) - base_value
    dealer_gain = base_value - value(engine, base_lead, answer)

    print(f'\n  solved gap             {sum(solved_gap):+.4f} points/hand '
          f'({sum(solved_gap) / max(sum(base_gap), 1e-12):.1%} of delta left)')
    print(f'  value moved            {solved_value - base_value:+.4f}')
    print(f'  pone head gain         {pone_gain:+.4f} points/hand')
    print(f'  dealer head gain       {dealer_gain:+.4f} points/hand')
    return engine


if __name__ == '__main__':
    report()
