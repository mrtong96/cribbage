"""
Pricing a discard by win probability instead of points (DESIGN.md §8.1.2, §6.2).

Stage 1 (§6.3) values a throw in points: what the keep shows, what it pegs, his heels, the crib.
That is the right objective only if a point is worth the same everywhere, and §1 is the claim that
it is not — at 118-120 a throw that maximises expected points can be strictly worse than one that
maximises the chance of taking three of them right now.

This prices the same fifteen throws against `W`:

    value(throw) = (1 - carried) * share[seat, needs_hero, needs_villain]
                 + Σ  P(Δ_hero, Δ_villain | keep, throw, seat) * W(s_h + Δ_h, s_v + Δ_v, other)

which is **one step of §8.1's sweep**, written against the keep-conditioned outcome distribution
(§8.1.2) rather than the unconditioned kernel. Reusing that form is deliberate: the discard is then
consistent with the `W` it reads, rather than a second description of the same recursion drifting
away from it. `share` is `ordered.py`'s race, exact and already validated — the sweep it came from
matches the measured oracle to an RMSE of 0.0018.

**What is approximate here, stated rather than buried.**

  * `P(Δ_hero, Δ_villain | keep)` is taken as the **product of its marginals**. Measured cost on the
    unconditioned kernel is a total variation of 0.025 (§7.1.1);
  * `share` is not conditioned on the keep. Who reaches a threshold first is a question about award
    *order*, which the keep influences far less than it influences magnitude;
  * the opponent's throw distribution is `solved+pegging`'s and is not re-solved against `W`. That
    not a shortcut around the question but the question itself: whether changing **only** the
    hero's discard, with the pegging model and the opponent both held fixed, improves the win rate.

**The far-from-target shortcut.** When neither player can reach the target this hand, every
terminal term vanishes and the whole expression collapses to a dot product against `W`. Most of a
game is spent there, so it is worth taking, and it is exact rather than a heuristic.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_4.src.discard.nodes import THROWS, nodes
from version_4.src.discard.serving import canonical_view
from version_4.src.lattice.state import SEAT_SLOTS
from version_4.src.rules.cards import Card
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.by_keep import (CAP, PHASE_FOE_PLAY,
                                                   PHASE_FOE_SHOW, PHASE_HEELS,
                                                   PHASE_OWN_PLAY, PHASE_OWN_SHOW)

#: a keep needs at least this many observations before its distribution is trusted; below it the
#: caller falls back to the points ranking rather than inventing a distribution (§8.1.2)
MIN_SEEN = 200

#: walk the hand phase by phase once either player is within this of the target. Further out the
#: terminal mass is negligible and the cheaper totals path is equivalent — the walk costs a grid
#: per candidate, so it is spent only where the ordering can decide a game.
CLOSE = 26


@njit(cache=True)
def _award_one(grid, dist, to_hero):
    """
    Hand one phase's points to a single seat, and split off whoever that carried over the line.

    Returns `(surviving grid, mass the receiver won with)`. Only the receiver can cross here, so
    there is no tie to resolve — the phases where one seat scores alone are the easy ones.
    """
    wants_hero, wants_villain = grid.shape
    out = np.zeros((wants_hero, wants_villain))
    won = 0.0
    for own in range(wants_hero):
        for other in range(wants_villain):
            mass = grid[own, other]
            if mass <= 0.0:
                continue
            for points in range(CAP):
                weight = dist[points] * mass
                if weight <= 0.0:
                    continue
                if to_hero:
                    if own + points >= wants_hero:
                        won += weight
                    else:
                        out[own + points, other] += weight
                else:
                    if other + points >= wants_villain:
                        won += weight
                    else:
                        out[own, other + points] += weight
    return out, won


@njit(cache=True)
def _award_play(grid, own_dist, foe_dist):
    """
    The play, the one phase where both seats score.

    Returns `(grid, hero won, villain won, drawn)`. When both cross during the play the award
    order inside it decides the game and this model cannot see that far, so the mass is called a
    draw — §8.1.2's crude step, isolated to the one place it applies. Every other phase belongs to
    a single seat, so this is the only tie the walk can produce.
    """
    wants_hero, wants_villain = grid.shape
    out = np.zeros((wants_hero, wants_villain))
    hero_won = 0.0
    villain_won = 0.0
    drawn = 0.0
    for own in range(wants_hero):
        for other in range(wants_villain):
            mass = grid[own, other]
            if mass <= 0.0:
                continue
            for mine in range(CAP):
                weight_mine = own_dist[mine] * mass
                if weight_mine <= 0.0:
                    continue
                for theirs in range(CAP):
                    weight = weight_mine * foe_dist[theirs]
                    if weight <= 0.0:
                        continue
                    crossed_hero = own + mine >= wants_hero
                    crossed_villain = other + theirs >= wants_villain
                    if crossed_hero and crossed_villain:
                        drawn += weight
                    elif crossed_hero:
                        hero_won += weight
                    elif crossed_villain:
                        villain_won += weight
                    else:
                        out[own + mine, other + theirs] += weight
    return out, hero_won, villain_won, drawn


@njit(cache=True)
def _award_joint(grid, joint):
    """
    The play with a **joint** distribution over `(hero points, villain points)`.

    `_award_play` takes two marginals and multiplies them, which asserts that what the hero pegs and
    what the villain pegs are independent. They are not: they come out of the same eight cards, and
    a solver that computes the play produces the joint directly (§18.6 W4). Passing the outer
    product here reproduces `_award_play` exactly, which is what pins the two together.
    """
    wants_hero, wants_villain = grid.shape
    out = np.zeros((wants_hero, wants_villain))
    hero_won = 0.0
    villain_won = 0.0
    drawn = 0.0
    for own in range(wants_hero):
        for other in range(wants_villain):
            mass = grid[own, other]
            if mass <= 0.0:
                continue
            for mine in range(joint.shape[0]):
                for theirs in range(joint.shape[1]):
                    weight = joint[mine, theirs] * mass
                    if weight <= 0.0:
                        continue
                    crossed_hero = own + mine >= wants_hero
                    crossed_villain = other + theirs >= wants_villain
                    if crossed_hero and crossed_villain:
                        drawn += weight
                    elif crossed_hero:
                        hero_won += weight
                    elif crossed_villain:
                        villain_won += weight
                    else:
                        out[own + mine, other + theirs] += weight
    return out, hero_won, villain_won, drawn


@njit(cache=True)
def _shows(grid, phase, crib_dist, hero_deals, win, hero, villain, slot):
    """
    Everything after the play: the pone shows, then the dealer, then the crib (§3.4).

    Split out so the marginal walk, the joint walk and the boundary table are one copy of the award
    order rather than three. Getting that order wrong is the failure the whole endgame rests on, and
    three copies of it would be three chances to get it wrong differently.
    """
    span_hero, span_villain = grid.shape
    taken = 0.0
    grid, won = _award_one(grid, phase[PHASE_OWN_SHOW] if not hero_deals
                           else phase[PHASE_FOE_SHOW], not hero_deals)
    if not hero_deals:
        taken += won
    grid, won = _award_one(grid, phase[PHASE_FOE_SHOW] if not hero_deals
                           else phase[PHASE_OWN_SHOW], hero_deals)
    if hero_deals:
        taken += won
    grid, won = _award_one(grid, crib_dist, hero_deals)
    if hero_deals:
        taken += won

    carried = 0.0
    for own in range(span_hero):
        for other in range(span_villain):
            mass = grid[own, other]
            if mass > 0.0:
                carried += mass * win[hero + own, villain + other, 1 - slot]
    return taken + carried


@njit(cache=True)
def _before_one(after, dist, to_hero, wants_hero, wants_villain):
    """
    One award applied **backwards**: the value before it, given the value after it.

    The forward walk pushes mass through a phase; this pulls a value back through the same phase. It
    is the same arithmetic transposed, and it is what lets a boundary table be built in a few grid
    passes instead of one walk per cell — §18.7's factorisation, which is the difference between a
    lookup and 447 million walks a state.
    """
    out = np.zeros_like(after)
    span_hero, span_villain = after.shape
    for own in range(span_hero):
        for other in range(span_villain):
            value = 0.0
            for points in range(len(dist)):
                weight = dist[points]
                if weight <= 0.0:
                    continue
                if to_hero:
                    landed = own + points
                    value += weight * (1.0 if landed >= wants_hero else after[landed, other])
                else:
                    landed = other + points
                    value += weight * (0.0 if landed >= wants_villain else after[own, landed])
            out[own, other] = value
    return out


@njit(cache=True)
def boundary(phase, crib_dist, wants_hero, wants_villain, hero_deals, win, hero, villain, slot):
    """
    `G[a, b]` — the hero's win probability having banked `(a, b)` when the play ends.

    This is what a `W`-valued pegging leaf reads. The head and tail carry the point pair the play
    left (§18.6 W3); everything after the play is the same for every leaf of one hand, so it is
    computed once per score into this table and a leaf becomes an index rather than a walk.

    Built by running the shows **backwards** from the hand boundary, so it costs a few grid passes
    rather than one forward walk per cell.

    **Linear in `crib_dist`**, which §18.6 W6 relies on: the crib is the one term a *throw* changes
    rather than a keep, so passing a point mass at each possible crib score gives a basis a caller
    can recombine, instead of rebuilding the whole solve per candidate throw.
    """
    span_hero = min(wants_hero, 2 * CAP)
    span_villain = min(wants_villain, 2 * CAP)
    table = np.zeros((span_hero, span_villain))
    for own in range(span_hero):
        for other in range(span_villain):
            table[own, other] = win[hero + own, villain + other, 1 - slot]

    # backwards is the reverse of the award order: the crib, then the dealer's show, then the pone's
    table = _before_one(table, crib_dist, hero_deals, span_hero, span_villain)
    table = _before_one(table, phase[PHASE_OWN_SHOW] if hero_deals else phase[PHASE_FOE_SHOW],
                        hero_deals, span_hero, span_villain)
    table = _before_one(table, phase[PHASE_FOE_SHOW] if hero_deals else phase[PHASE_OWN_SHOW],
                        not hero_deals, span_hero, span_villain)
    return table


@njit(cache=True)
def walk_joint(phase, crib_dist, joint, wants_hero, wants_villain, hero_deals,
               win, hero, villain, slot):
    """`_walk` with the play supplied as a joint distribution instead of two marginals."""
    span_hero = min(wants_hero, 2 * CAP)
    span_villain = min(wants_villain, 2 * CAP)
    grid = np.zeros((span_hero, span_villain))
    grid[0, 0] = 1.0
    taken = 0.0

    grid, won = _award_one(grid, phase[PHASE_HEELS], hero_deals)
    if hero_deals:
        taken += won

    grid, hero_won, _villain_won, drawn = _award_joint(grid, joint)
    taken += hero_won

    return taken + 0.5 * drawn + _shows(grid, phase, crib_dist, hero_deals,
                                        win, hero, villain, slot)


@njit(cache=True)
def _walk(phase, crib_dist, wants_hero, wants_villain, hero_deals, win, hero, villain, slot):
    """
    Play one keep's hand phase by phase, in the order the rules award (§3.4).

    Heels, the play, the pone's show, the dealer's show, the crib. Two keeps with the same totals
    but different schedules part company here: a keep that takes its points in the play crosses a
    whole phase before one that waits for its show, and a race table keyed only by points-needed
    cannot tell them apart.
    """
    span_hero = min(wants_hero, 2 * CAP)
    span_villain = min(wants_villain, 2 * CAP)
    grid = np.zeros((span_hero, span_villain))
    grid[0, 0] = 1.0
    taken = 0.0
    drawn = 0.0

    # 1. his heels, to the dealer
    grid, won = _award_one(grid, phase[PHASE_HEELS], hero_deals)
    if hero_deals:
        taken += won

    # 2. the play, where both score and the only tie can happen
    grid, hero_won, _, tie = _award_play(grid, phase[PHASE_OWN_PLAY], phase[PHASE_FOE_PLAY])
    taken += hero_won
    drawn += tie

    # 3, 4. the pone shows, then the dealer, then the crib — see `_shows`
    return taken + 0.5 * drawn + _shows(grid, phase, crib_dist, hero_deals,
                                        win, hero, villain, slot)


@njit(cache=True)
def _price(keeps, throws, mine, theirs, crib, seen, thrown, win, share, phase,
           hero, villain, slot, target, close, out, usable):
    """
    Value each candidate throw at one score, in win probability.

    `keeps[j]` and `throws[j]` name the keep and throw class of candidate `j`. The crib folds onto
    whichever side holds the deal — a one-dimensional convolution, not a third loop — and the
    remaining sum runs only over outcomes where *neither* player reaches their threshold. Everything
    else is terminal by definition and is priced in one lookup, so the bounds do the work that an
    explicit crossing test would otherwise repeat for every cell.
    """
    span = 2 * CAP
    gained_hero = np.empty(span, np.float64)
    gained_villain = np.empty(span, np.float64)

    wants_hero = target - hero
    wants_villain = target - villain
    hero_deals = slot == 1
    # close enough that who crosses first can decide the game, so the schedule has to be walked
    walking = min(wants_hero, wants_villain) <= close

    for j in range(len(keeps)):
        keep = keeps[j]
        throw = throws[j]
        if seen[keep] < MIN_SEEN or thrown[throw] <= 0:
            usable[j] = False
            out[j] = 0.0
            continue
        usable[j] = True

        if walking:
            out[j] = _walk(phase[keep], crib[throw], wants_hero, wants_villain, hero_deals,
                           win, hero, villain, slot)
            continue

        for index in range(span):
            gained_hero[index] = 0.0
            gained_villain[index] = 0.0

        if hero_deals:
            for own in range(CAP):
                weight = mine[keep, own]
                if weight > 0.0:
                    for extra in range(CAP):
                        if crib[throw, extra] > 0.0:
                            gained_hero[own + extra] += weight * crib[throw, extra]
            for other in range(CAP):
                gained_villain[other] = theirs[keep, other]
        else:
            for own in range(CAP):
                gained_hero[own] = mine[keep, own]
            for other in range(CAP):
                weight = theirs[keep, other]
                if weight > 0.0:
                    for extra in range(CAP):
                        if crib[throw, extra] > 0.0:
                            gained_villain[other + extra] += weight * crib[throw, extra]

        carried = 0.0
        value = 0.0
        for own in range(min(span, wants_hero)):
            weight = gained_hero[own]
            if weight <= 0.0:
                continue
            for other in range(min(span, wants_villain)):
                pair = weight * gained_villain[other]
                if pair > 0.0:
                    carried += pair
                    value += pair * win[hero + own, villain + other, 1 - slot]
        out[j] = value + (1.0 - carried) * share[slot, wants_hero, wants_villain]


class Pricer:
    """
    Values the fifteen throws of a six-card hand at a given score.

    Holds the three tables a valuation needs — the keep-conditioned outcomes, the race, and `W` —
    so a caller constructs this once and asks it per decision.
    """

    def __init__(self, by_keep, race, solved, target: int = TARGET, close: int = CLOSE):
        self.mine, self.theirs, self.crib = by_keep.distribution()
        self.seen = by_keep.seen
        self.thrown = by_keep.thrown
        self.phase = by_keep.phases()
        self.share = np.ascontiguousarray(race.share(), dtype=np.float64)
        self.win = np.ascontiguousarray(solved.win, dtype=np.float64)
        self.target = target
        self.close = close

    def points(self, seat: Seat, keeps, throws) -> np.ndarray:
        """
        The same candidates ranked by expected **points**, from the same sampled tables.

        The control §6.2's shape measurement needs. Comparing a win-rate choice against stage 1's
        exactly-enumerated points choice mixes two differences: the objective, and the fact that
        this estimator marginalises where stage 1 conditions on the six cards held. Ranking by
        points *here* holds the estimator fixed, so what is left is the objective alone.
        """
        slot = SEAT_SLOTS.index(seat)
        span = np.arange(self.mine.shape[-1], dtype=np.float64)
        mine = self.mine[keeps, slot] @ span
        theirs = self.theirs[keeps, slot] @ span
        crib = self.crib[throws, slot] @ span
        return (mine - theirs) + (crib if seat is Seat.DEALER else -crib)

    def values(self, seat: Seat, keeps, throws, hero: int, villain: int):
        """
        `(value, usable)` for each candidate, in win probability.

        Args:
            keeps, throws: the keep class and throw class of each of the fifteen options.
            hero, villain: scores before the hand, from the hero's side.
        """
        slot = SEAT_SLOTS.index(seat)
        keeps = np.ascontiguousarray(keeps, dtype=np.int64)
        throws = np.ascontiguousarray(throws, dtype=np.int64)
        out = np.zeros(len(keeps), dtype=np.float64)
        usable = np.zeros(len(keeps), dtype=np.bool_)
        _price(keeps, throws,
               np.ascontiguousarray(self.mine[:, slot]),
               np.ascontiguousarray(self.theirs[:, slot]),
               np.ascontiguousarray(self.crib[:, slot]),
               np.ascontiguousarray(self.seen[:, slot]),
               np.ascontiguousarray(self.thrown[:, slot]),
               self.win, self.share, np.ascontiguousarray(self.phase[:, slot]),
               hero, villain, slot, self.target, self.close, out, usable)
        return out, usable


class WinDiscards:
    """
    Stage 1 re-priced against `W` at the current board, as a `Policy.rate_throws`.

    Mirrors `discard/serving.py:SolvedDiscards` — same canonical view, same physical-pair keys — so
    the two can be swapped into a policy and compared with nothing else changed. That is the whole
    experiment: the pegging model, the opponent and the rules are held fixed, and only the rule for
    choosing a throw moves.

    **It needs the board, which a `Player` is otherwise not given.** §11.1 keeps the player surface
    stateless on purpose, so the score arrives through a separate `observe` rather than by widening
    `discard`: a policy that wants more context asks for it, and the rules engine stays ignorant of
    why (§7.2).

    **The fallback is whole-hand, not per-throw.** A keep with too few observations has no
    trustworthy distribution, and a win probability cannot be compared against a points value on the
    same axis — mixing the two scales would silently prefer whichever happened to be numerically
    larger. So if any option is unusable the entire decision reverts to the points policy, and
    `fallbacks` counts how often that happened rather than letting it pass unseen.
    """

    def __init__(self, pricer: Pricer, points, switch: int = None):
        self.pricer = pricer
        self.points = points
        self.switch = switch
        self.decisions = 0
        self.fallbacks = 0

    def values(self, seat: Seat, six: tuple[Card, ...],
               board: tuple[int, int] = (0, 0)) -> dict[frozenset, float]:
        """What each of the fifteen throws is worth **in win probability**, by physical pair."""
        hero, villain = board
        # `switch` confines the win-rate objective to the endgame. Far from the target `W` is very
        # nearly affine in points, so the two objectives agree there and the only thing that can
        # differ is the *estimator* — the points path enumerates exactly with blockers, this one
        # reads a sampled marginal. Restricting the swap isolates which of the two is responsible.
        if self.switch is not None and max(hero, villain) < self.pricer.target - self.switch:
            return self.points.values(seat, six)

        node, ordered = canonical_view(six)
        table = nodes()
        priced, usable = self.pricer.values(
            seat, table.keep_index[node].astype(np.int64),
            table.throw_class[node].astype(np.int64), hero, villain)

        self.decisions += 1
        if not usable.all():
            self.fallbacks += 1
            return self.points.values(seat, six)
        return {frozenset((ordered[a], ordered[b])): float(priced[slot])
                for slot, (a, b) in enumerate(THROWS)}

    def rate(self, seat: Seat, six: tuple[Card, ...], options, memory=None) -> np.ndarray:
        """
        `Policy.rate_throws`: a value per option, in the caller's own ordering.

        The board arrives through `memory`, which `Bot` fills from what the driver observed. That
        channel is per-bot, so two bots playing this same policy never see each other's score —
        which storing it on this object would have allowed, silently and only sometimes.
        """
        board = (memory or {}).get('board', (0, 0))
        priced = self.values(seat, six, board)
        return np.array([priced[frozenset(option)] for option in options], dtype=float)

    @property
    def fallback_rate(self) -> float:
        return self.fallbacks / self.decisions if self.decisions else 0.0
