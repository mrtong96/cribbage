"""
Pricing a lay by sampling, because nothing stored gives it (DESIGN.md §12.6).

The discard has a closed form in the artifacts a solve already writes -- the pegging vectors for
points, `G` for win probability (`advise.Discarding`). The **play** does not: the stored average
strategy says what the model would do at a node, not what each alternative was worth, and the values
that would answer that are the size of the head. So a lay is estimated, and four decisions make the
estimate worth reading.

**Both seats play the served model for the rest of the hand.** The opponent is an expert, not a
sampler: the board's own solution inside the band and the EV model outside it (§5.2). Nothing is
re-solved -- a head is fourteen minutes at the standard size, and a review that took fourteen
minutes a decision is not a trainer.

**That is what makes the estimator unbiased rather than merely cheap.** With both seats on the
served average and the opponent's cards drawn from the belief that strategy induces, a rollout is a
sampled draw of exactly the counterfactual value CFR accumulates internally -- the `counter` that
`Head.step` folds into regret every iteration. The sampled cost and the exact one are the same
quantity, differing only by an error bar this module computes.

**Common random numbers across the alternatives**, which is §9.2's pairing applied to one decision.
Every legal card is tried against the *same* sampled continuations -- same opponent hands, same
starters, same draws -- so the shared noise cancels in the difference instead of being averaged
down. That is what lets a few hundred rollouts order alternatives a naive estimator would need far
more to separate.

**The opponent's hand is drawn from the model's own belief, not uniformly.** A uniform draw is a
different game; it is wrong in the direction that flatters whichever play beats a random opponent,
and nothing about the output would look incorrect. Conditioning is exact on the discard -- the
sampled six are run through the model's own discard and rejected unless the result could have laid
what this opponent has laid. It is **not** exact on the play: a seat that could have laid those
cards is accepted regardless of how likely its policy was to choose them, which is the one
approximation left in this path and is named here rather than left to be discovered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from version_5.src.jit import dealing
from version_5.src.model import board as boardmod
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import Size


@dataclass(frozen=True, slots=True)
class Sampled:
    """One alternative's estimate: the mean outcome and the error that §12.5 gates on."""

    action: int
    win: float
    points: float
    error: float
    #: the standard error of `points`. **Carried separately**, because the two units have wildly
    #: different scales -- a win probability lives in `[0, 1]` and a hand's differential spans tens
    #: of points -- so one error bar cannot gate both, and §12.5 gates on whichever unit the model
    #: optimised (§12.4)
    points_error: float = 0.0
    draws: int = 0

    def __repr__(self) -> str:
        return (f'<lay {self.action}: {self.win:.4f} +/- {self.error:.4f} W, '
                f'{self.points:+.3f} +/- {self.points_error:.3f} pts over {self.draws:,}>')


class Deal:
    """
    One sampled continuation: the opponent's six cards, drawn consistently with what is public.

    Held as an object rather than a tuple because the same draw is replayed for every alternative
    (§9.2's common random numbers), and what has to be identical between arms is exactly this.
    """

    __slots__ = ('opponent', 'keep', 'thrown')

    def __init__(self, opponent, keep, thrown):
        self.opponent = opponent
        self.keep = keep
        self.thrown = thrown


#: What a rollout needs from a model, as two callables rather than an object:
#:
#:   * `throw(six, seat) -> the two cards that seat throws`, from raw cards -- because the opponent
#:     is being *sampled*, so there is no `PlayerState` to hand it;
#:   * `lay(view) -> a card`, from a projection, which is the ordinary policy interface (§6.1).
#:
#: Two callables and not a `Bot`, so the same code prices a rung, a stored model or a stub without
#: any of them having to pretend to be the others.
def deals_for(size: Size, state, throw, draws: int, rng, tries: int = 200) -> list:
    """
    `draws` opponent hands consistent with the public record, by rejection.

    Conditioning on what the hero holds is **not** rejection: its six cards and the starter are
    removed from the deck and the opponent's six are dealt from what is left, which is direct. What
    is rejected is policy-inconsistency -- a six whose discard under the model would not have kept
    the cards this opponent has already laid. That is exact for a discard that is an argmax, which
    §10.1 records the stored throws as being.

    Raises rather than returning short: a caller that silently got a hundred draws where it asked
    for a thousand would report an error bar three times too small.
    """
    # **the hero's own laid cards count as seen too.** They have left `held`, so a stock built from
    # `held | thrown` alone would deal them back to the opponent and the two hands would overlap --
    # which `hand.play` refuses, loudly, rather than quietly pricing an impossible deal
    slots = [row[0] for row in state.public]
    ours = slot_of(state.seat)
    mine = set(state.held) | set(state.thrown) | {
        card for slot, card in zip(slots, state.played) if slot == ours}
    laid = [card for slot, card in zip(slots, state.played) if slot != ours]
    seen = mine | set(laid) | ({state.starter} if state.starter is not None else set())
    stock = [card for card in range(size.deck) if card not in seen]

    got, spent = [], 0
    while len(got) < draws and spent < draws * tries:
        spent += 1
        pick = rng.choice(len(stock), size.dealt - len(laid), replace=False)
        six = tuple(sorted(laid + [stock[int(i)] for i in pick]))
        thrown = tuple(throw(six, state.seat.other))
        keep = tuple(card for card in six if card not in thrown)
        if any(card not in keep for card in laid):
            continue                       # this six would not have laid what we watched it lay
        got.append(Deal(six, keep, thrown))
    if len(got) < draws:
        raise Inconsistent(
            f'only {len(got)} of {draws} opponent hands were consistent with the public record '
            f'after {spent} tries. Reporting an error bar from a short sample would understate it '
            f'by sqrt({draws}/{max(len(got), 1)}). If the opponent is not the model this belief '
            f'came from, that is the reason and it is not fixable by sampling harder.')
    return got


class Inconsistent(RuntimeError):
    """
    The belief cannot explain what the opponent has already laid.

    Raised rather than worked around, and typed so a caller can tell it from a real failure. The
    belief is the *model's* own discard (§10.1), so a seat that is not playing the model can hold a
    keep the model would never have kept -- and then no sampled six is consistent with the record.

    Falling back to a uniform draw would be the silent fix and is the one thing this module refuses:
    it is a different game, wrong in the direction that flatters whichever play beats a random
    opponent, and nothing about the output would look incorrect. A caller's options are to price
    nothing here (§12.5) or to sample against a belief that matches the opponent it is facing.
    """


#: Separates one continuation's policy stream from the next. Any large odd number does; it is named
#: so that a reader sees the streams are derived rather than shared.
STREAM = 1_000_003


def lay_values(size: Size, state, throw, lay, lattice, board, draws: int = 500,
               seed: int = 0, reseed=None) -> list:
    """
    Every legal card, priced by rollout on one shared set of continuations.

    **One hand, not one game.** A rollout resumes this hand, plays it out with both seats on the
    served model, and then reads `W` at the resulting board -- which is §5.1's leaf, so the same
    sample yields the point differential and the win probability at no extra cost (§12.4).

    The hero's scoring hand is its *keep*, which is what it still holds plus what it has already
    laid -- `state.played` filtered to its own slot. That is the reason a projection carries the
    cards and not only the ranks.
    """
    rng = np.random.default_rng(seed)
    legal = state.legal
    theirs = deals_for(size, state, throw, draws, rng)

    mine = slot_of(state.seat)
    laid = [card for slot, card in zip((row[0] for row in state.public), state.played)
            if slot == mine]
    keep = tuple(sorted(tuple(state.held) + tuple(laid)))
    replay = list(state.played)

    out = []
    for card in legal:
        wins = np.zeros(len(theirs))
        points = np.zeros(len(theirs))
        for at, one in enumerate(theirs):
            # **the policy's own draws are paired too, not just the opponent's cards.** Without
            # this the arms share their continuations but not the randomness spent playing them,
            # so the difference carries noise the pairing was supposed to cancel -- and the whole
            # call stops being reproducible, which §12.7 needs for a review to be re-derivable
            if reseed is not None:
                reseed(seed * STREAM + at)
            wins[at], points[at] = _once(size, state, lay, lattice, board,
                                         keep, one, replay, card)
        many = len(wins) > 1
        out.append(Sampled(
            action=int(card),
            win=float(wins.mean()), points=float(points.mean()),
            error=float(wins.std(ddof=1) / math.sqrt(len(wins))) if many else 0.0,
            points_error=float(points.std(ddof=1) / math.sqrt(len(points))) if many else 0.0,
            draws=len(theirs)))
    return out


def _once(size: Size, state, lay, lattice, board, keep, drawn, replay, card) -> tuple:
    """
    Resume this hand, force `card`, then let the model finish it. Returns `(win, points)`.

    The recorded lays are forced by **rank**, not by identity: §3.2 reads no suit during the play,
    so any card of the right rank from the right hand reproduces the same public state -- and the
    sampled opponent holds different suits from whoever actually sat there.
    """
    # `hand.play` runs §5.3's event 0 itself, so it is handed the **six** each seat was dealt and
    # the discard callback below returns the throws that are already known. Rebuilding the six from
    # `keep + thrown` is exact: the hero's keep is what it holds plus what it has laid, and the
    # opponent's six is what was sampled.
    thrown = {state.seat: tuple(state.thrown), state.seat.other: drawn.thrown}
    six = {state.seat: tuple(sorted(keep + thrown[state.seat])),
           state.seat.other: tuple(sorted(drawn.opponent))}
    deal = rules_hand.Deal(six[Seat.PONE], six[Seat.DEALER], state.starter)

    forced = list(replay) + [card]
    at = {'n': 0}

    def discard(_state, _thrown=thrown):
        return _thrown[_state.seat]

    def choose(view, _forced=forced, _at=at):
        if _at['n'] < len(_forced):
            want = _forced[_at['n']] // size.suits
            _at['n'] += 1
            for one in view.legal:
                if one // size.suits == want:
                    return one
        return lay(view)

    played = rules_hand.play(deal, {s: board[slot_of(s)] for s in SEAT_SLOTS}, size,
                             discard, choose)

    # §5.1's leaf, and the reason one rollout yields both units: a hand either ends the game or
    # hands the board on, and `lattice.at` values the hand-on. `winrate` is not used because it
    # reads the award ladder to decide who crossed, and `play` has already decided that.
    gained = played.scores[Seat.PONE] - board[0]
    theirs = played.scores[Seat.DEALER] - board[1]
    if played.winner is Seat.PONE:
        win = 1.0
    elif played.winner is Seat.DEALER:
        win = 0.0
    else:
        # the deal alternates, so the pone of this hand is the dealer of the next (§5.6). That flip
        # lives in `winrate`; here it is the seat the lattice is read for
        pone, dealer = boardmod.successor(board, gained, theirs)
        win = lattice.at(pone, dealer, Seat.DEALER)

    if state.seat is Seat.PONE:
        return float(win), float(gained - theirs)
    return float(1.0 - win), float(theirs - gained)
