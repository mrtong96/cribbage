"""
Exact exploitability on a game small enough to solve (DESIGN.md §4.6, §7.4, §9.2.3).

`pegging/exploit.py` reports `δ_peg` through three approximations stacked on each other: a belief
tree, a pruning threshold of 1e-5, and a population truncated to the 150 likeliest holdings a seat.
None of them has ever been checked against a known answer, because for cribbage there is no known
answer. This module supplies one, for games shrunk until there is.

**Nothing here is approximate.** Every deal is enumerated with its true multiplicity, every belief
carries every holding still possible however unlikely, and no threshold appears anywhere. It is
written for obviousness rather than speed — the whole point is that it should be easy to believe.

**Why maximizing at each belief node gives a true best response.** With the opponent's strategy
fixed, the game stops being a game: it is a single-agent problem in which the state is the
responder's belief, and the optimal policy over belief states is exactly what backward induction
finds. That argument is standard and it is also easy to get subtly wrong, so
`tests/mini/test_exact.py` checks it the blunt way on the smallest games — by enumerating **every
deterministic strategy** the responder has and taking the maximum. The oracle has to agree with
brute force before it is allowed to judge anything else.

**What it is for.** Three numbers nobody in this project has measured:

  * whether the belief tree finds the true best response at all;
  * what the 1e-5 pruning costs, against no pruning;
  * what truncating to 150 holdings costs, against enumerating the lot — the largest unmeasured
    term in `δ_peg`, and the one most likely to explain the gap against v3.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from version_4.src.mini_pegging.rules import (Game, State, advance, deals, legal, opening,
                                      play, score_lay)

#: a belief is `{opponent holding: probability}`
Belief = dict


@dataclass(frozen=True, slots=True)
class Gap:
    """Exact exploitability of one policy, from one seat."""

    seat: int
    best_response: float
    policy: float
    holdings: int

    @property
    def gap(self) -> float:
        return self.best_response - self.policy

    def __str__(self) -> str:
        return (f'seat {self.seat}: exploitability {self.gap:+.6f} '
                f'(best response {self.best_response:+.4f}, policy {self.policy:+.4f}) '
                f'over {self.holdings} holdings, exhaustive')


def infoset(state: State, seat: int) -> tuple:
    """
    Everything `seat` legitimately observes.

    The **full** information set, with no abstraction: the whole current series rather than a
    truncated tail, and no flush bucket. §9.1's key is a lossy view of this, and keeping the exact
    one here is what will later let the abstraction's cost be measured rather than assumed.
    """
    return (seat, state.hands[seat], state.total, state.series,
            len(state.hands[1 - seat]), state.declined[1 - seat])


def uniform(game: Game):
    """A policy that spreads evenly over the legal ranks — the control."""
    def choose(state: State, seat: int) -> dict:
        options = legal(game, state, seat)
        return {rank: 1.0 / len(options) for rank in options}
    return choose


def greedy(game: Game):
    """Take the points on offer now, breaking ties evenly. Better than uniform, far from optimal."""
    def choose(state: State, seat: int) -> dict:
        options = legal(game, state, seat)
        scored = {}
        for rank in options:
            _, awards = play(game, state, rank)
            scored[rank] = sum(points for who, points in awards if who == seat)
        best = max(scored.values())
        winners = [rank for rank, value in scored.items() if value == best]
        return {rank: 1.0 / len(winners) for rank in winners}
    return choose


def _normalise(weights: dict) -> dict:
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()} if total else {}


def _value(game: Game, policy, me: int, state: State, belief: Belief, maximize: bool,
           memo: dict) -> float:
    """
    Expected differential — my points minus theirs — from here to the end of the hand.

    `state.hands[1 - me]` is ignored throughout: what the responder knows about the opponent is
    the belief, and reading the real holding would make this clairvoyant rather than a best
    response.
    """
    if not state.hands[me] and not any(hand for hand in belief):
        return 0.0

    key = (state.hands[me], state.total, state.series, state.turn, state.last,
           state.declined, tuple(sorted(belief.items())), maximize)
    if key in memo:
        return memo[key]

    them = 1 - me
    if state.turn == me:
        result = _mine(game, policy, me, state, belief, maximize, memo)
    else:
        result = _theirs(game, policy, me, state, belief, maximize, memo)
    memo[key] = result
    return result


def _with(state: State, me: int, mine: tuple, theirs: tuple) -> State:
    hands = (mine, theirs) if me == 0 else (theirs, mine)
    return State(hands, state.series, state.total, state.turn, state.last, state.declined)


def _mine(game, policy, me, state, belief, maximize, memo) -> float:
    them = 1 - me
    options = legal(game, state, me)
    if not options:
        # I decline. The opponent's holdings split on whether they can continue.
        total = 0.0
        for group, can in ((True, True), (False, False)):
            part = {hand: weight for hand, weight in belief.items()
                    if bool(legal(game, _with(state, me, state.hands[me], hand), them)) == can}
            if not part:
                continue
            mass = sum(part.values())
            probe = _with(state, me, state.hands[me], next(iter(part)))
            moved, awards = advance(game, probe)
            gained = sum(points if who == me else -points for who, points in awards)
            total += mass * (gained + _value(game, policy, me, moved, _normalise(part),
                                             maximize, memo))
        return total

    scored = []
    for rank in options:
        # the opponent's cards are irrelevant to *my* lay, so any consistent holding serves
        probe = _with(state, me, state.hands[me], next(iter(belief)) if belief else ())
        moved, awards = play(game, probe, rank)
        gained = sum(points if who == me else -points for who, points in awards)
        after = _with(moved, me, moved.hands[me], ())
        scored.append(gained + _value(game, policy, me,
                                      State(after.hands if me == 1 else after.hands,
                                            moved.series, moved.total, moved.turn, moved.last,
                                            moved.declined),
                                      belief, maximize, memo))

    if maximize:
        return max(scored)
    weights = policy(_with(state, me, state.hands[me], ()), me)
    return sum(weights.get(rank, 0.0) * value for rank, value in zip(options, scored))


def _theirs(game, policy, me, state, belief, maximize, memo) -> float:
    them = 1 - me
    branches: dict = {}
    stuck: dict = {}

    for hand, weight in belief.items():
        full = _with(state, me, state.hands[me], hand)
        options = legal(game, full, them)
        if not options:
            stuck[hand] = weight
            continue
        for rank, share in policy(full, them).items():
            if share <= 0:
                continue
            moved, awards = play(game, full, rank)
            gained = sum(points if who == me else -points for who, points in awards)
            entry = branches.setdefault((rank, gained, moved.total, moved.series, moved.turn,
                                         moved.last, moved.declined), {})
            entry[moved.hands[them]] = entry.get(moved.hands[them], 0.0) + weight * share

    total = 0.0
    if stuck:
        mass = sum(stuck.values())
        probe = _with(state, me, state.hands[me], next(iter(stuck)))
        moved, awards = advance(game, probe)
        gained = sum(points if who == me else -points for who, points in awards)
        total += mass * (gained + _value(game, policy, me, moved, _normalise(stuck),
                                         maximize, memo))

    for (rank, gained, count, series, turn, last, declined), entry in branches.items():
        mass = sum(entry.values())
        after = State((state.hands[me], ()) if me == 0 else ((), state.hands[me]),
                      series, count, turn, last, declined)
        total += mass * (gained + _value(game, policy, me, after, _normalise(entry),
                                         maximize, memo))
    return total


def exploitability(game: Game, policy, seat: int) -> Gap:
    """
    Exact `δ_peg` for one seat: what a best response wins, minus what the policy wins.

    Both come from the same walk with one flag changed, so anything that would bias one biases the
    other and cancels out of the difference (§9.2.3).
    """
    table = list(deals(game))
    mine: dict = {}
    for first, second, weight in table:
        held, other = (first, second) if seat == 0 else (second, first)
        mine.setdefault(held, {})
        mine[held][other] = mine[held].get(other, 0.0) + weight

    total = sum(sum(row.values()) for row in mine.values())
    best = 0.0
    played = 0.0
    for held, others in mine.items():
        share = sum(others.values()) / total
        belief = _normalise(others)
        start = opening(game, held, next(iter(belief))) if seat == 0 else \
            opening(game, next(iter(belief)), held)
        blank = State((held, ()) if seat == 0 else ((), held), (), 0, 0, -1, (False, False))
        best += share * _value(game, policy, seat, blank, belief, True, {})
        played += share * _value(game, policy, seat, blank, belief, False, {})
    return Gap(seat, best, played, len(mine))


def pure_strategies(game: Game, policy, seat: int):
    """
    Every deterministic strategy the responder has, for the smallest games.

    Brute force, and the point of it: the belief-tree argument above is standard but easy to get
    subtly wrong, so on a game small enough to enumerate, the maximum over *all* pure strategies
    must equal what the tree reports. That is what makes the oracle an oracle.
    """
    sets: dict = {}
    for first, second, _ in deals(game):
        _collect(game, policy, seat, opening(game, first, second), sets)
    return sets


def _collect(game: Game, policy, seat: int, state: State, sets: dict) -> None:
    if state.done:
        return
    if not legal(game, state):
        moved, _ = advance(game, state)
        if moved != state:
            _collect(game, policy, seat, moved, sets)
        return
    options = legal(game, state)
    if state.turn == seat and len(options) > 1:
        sets.setdefault(infoset(state, seat), tuple(options))
    for rank in options:
        moved, _ = play(game, state, rank)
        _collect(game, policy, seat, moved, sets)


def value_of(game: Game, policy, seat: int, responder: dict) -> float:
    """
    Expected differential for a **fixed deterministic** responder, over every deal.

    No beliefs and no maximization — just the game played out. This is the ground truth the belief
    tree is checked against.
    """
    table = list(deals(game))
    total = sum(weight for _, _, weight in table)
    running = 0.0
    for first, second, weight in table:
        running += weight * _rollout(game, policy, seat, opening(game, first, second), responder)
    return running / total


def _rollout(game: Game, policy, seat: int, state: State, responder: dict) -> float:
    if state.done:
        return 0.0
    if not legal(game, state):
        moved, awards = advance(game, state)
        gained = sum(points if who == seat else -points for who, points in awards)
        if moved == state:
            return gained
        return gained + _rollout(game, policy, seat, moved, responder)

    options = legal(game, state)
    if state.turn == seat:
        chosen = responder.get(infoset(state, seat), options[0]) if len(options) > 1 \
            else options[0]
        moved, awards = play(game, state, chosen)
        gained = sum(points if who == seat else -points for who, points in awards)
        return gained + _rollout(game, policy, seat, moved, responder)

    total = 0.0
    for rank, share in policy(state, state.turn).items():
        if share <= 0:
            continue
        moved, awards = play(game, state, rank)
        gained = sum(points if who == seat else -points for who, points in awards)
        total += share * (gained + _rollout(game, policy, seat, moved, responder))
    return total


def by_lay(game: Game):
    """
    Take the points the card itself scores, ignoring gos and limits. Ties split evenly.

    Deliberately narrower than `greedy`: its value depends only on `(series, total, rank)`, so it
    can be computed **without knowing the opponent's holding**. That is what lets the identical
    policy be handed to `pegging/exploit.py`, whose interface sees an information set rather than a
    state — and comparing the two on the same policy is the entire point of the bridge.
    """
    def choose(state: State, seat: int) -> dict:
        options = legal(game, state, seat)
        scored = {rank: score_lay(game, state.series + (rank,), state.total + game.pips(rank))
                  for rank in options}
        best = max(scored.values())
        winners = [rank for rank, value in scored.items() if value == best]
        return {rank: 1.0 / len(winners) for rank in winners}
    return choose


def by_lay_source(game: Game):
    """
    `by_lay` in the shape `pegging/exploit.py` asks a policy for.

    Same numbers, different signature: the production responder passes an information set, not a
    state. Anything the two disagree about here would show up as the bridge failing, which is what
    it is for.
    """
    def source(seat_slot, count, own, series, opp_left, said_go, flush, options):
        scored = [score_lay(game, tuple(series) + (rank,), count + game.pips(rank))
                  for rank in options]
        best = max(scored)
        winners = [1.0 if value == best else 0.0 for value in scored]
        return np.array(winners) / sum(winners)
    return source


def uniform_source(game: Game):
    """`uniform` in the production responder's shape."""
    def source(seat_slot, count, own, series, opp_left, said_go, flush, options):
        return np.full(len(options), 1.0 / len(options))
    return source


def setting_for(game: Game):
    """
    The `Setting` that points `pegging/exploit.py` at a shrunk game.

    Holds every holding a seat can have and how often, taken from the exhaustive deal enumeration
    — so the production measurement runs over the *whole* population here, with no truncation, and
    any difference from `exploitability` is the tree rather than the sample.
    """
    weights: dict = {}
    for first, second, weight in deals(game):
        weights.setdefault(first, [0.0, 0.0])[0] += weight
        weights.setdefault(second, [0.0, 0.0])[1] += weight
    from version_4.src.pegging.exploit import Setting          # noqa: local, avoids a cycle

    holdings = tuple(sorted(weights))
    prior = np.array([weights[h] for h in holdings], dtype=float)
    prior /= prior.sum(axis=0, keepdims=True)
    return Setting(game=game, holdings=holdings, prior=prior,
                   flush=np.zeros_like(prior))
