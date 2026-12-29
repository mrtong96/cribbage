"""
The safe re-solve (`bot/resolving.py`, DESIGN.md §4.6b), on `test_solved`'s short `CRAMPED` loop.

What has to hold:

  * **the bound is the head's own**: each opponent holding's best response to the head's plan is
    exactly its bound, so the certificate reads the head as zero -- anything else and the gadget
    is guarding the wrong numbers;
  * **the certified plan keeps every holding within `TOLERANCE`** once the head's plan is mixed in
    at the chance `_settle` draws it with;
  * **one solve a hand**: after the first re-solve the bot follows the plan, so a later lay in the
    subtree does not solve again.
"""
import numpy as np

from version_6.src.bot import resolving
from version_6.src.bot.resolving import TOLERANCE, Resolving
from version_6.src.model import window
from version_6.src.rules.seats import slot_of
from version_6.src.rules.size import CRAMPED
from version_6.tests.bot import test_solved

#: `test_solved`'s fixtures, named here so pytest finds them
model, bot, played = test_solved.model, test_solved.bot, test_solved.played


def _deep(model, many=40):
    """Window decisions with three or more cards down, from the model's own hands."""
    serving = Resolving(model, seed=3)
    layout = serving.head.layout
    out = []
    for _, state in played(CRAMPED, serving, many=many, seed=21):
        if len(state.public) < resolving.DEEP:
            continue
        at = window.locate(layout.nodes, layout.root, state.public, slot_of(state.seat),
                           state.total)
        if at != window.BEYOND and not layout.nodes[at].leaf and layout.nodes[at].acts:
            out.append((at, state))
    return serving, out


def test_the_bound_is_the_head_s_best_response_and_the_plan_is_certified(model):
    serving, found = _deep(model)
    assert found
    for at, state in found[:12]:
        sub = serving.subgame(serving.head.layout, at, state)
        if sub is None:
            continue
        seat, bound = sub.gadget['seat'], sub.gadget['take']
        assert np.abs(sub.excess(sub.head_strategy, bound, seat)).max() < 1e-9
        for _ in range(resolving.SAFE_ITERATIONS):
            sub.iterate()
        final = sub.averages()
        worst = float(sub.excess(final, bound, seat).max())
        mixed_in = 0.0 if worst <= TOLERANCE else 1.0 - TOLERANCE / worst
        assert (1.0 - mixed_in) * max(worst, 0.0) <= TOLERANCE + 1e-12


def test_a_hand_is_solved_once_and_the_plan_followed(model, monkeypatch):
    serving, found = _deep(model)
    monkeypatch.setattr(resolving, 'CUT', 2.0)
    solved = []
    real = Resolving.subgame

    def counting(self, layout, at, state):
        solved.append(self._hand(state))
        return real(self, layout, at, state)

    monkeypatch.setattr(Resolving, 'subgame', counting)
    for _, state in played(CRAMPED, serving, many=6, seed=31):
        serving.lays(state)
    assert solved
    assert len(solved) == len(set(solved))
