"""
Deciding which bots play, and how many pairs each matchup gets (DESIGN.md §11.2.3, §11.3).

§11.3 derives how many pairs a claim needs and M3 calibrated the formula against the null. Then the
first real sweep ran a flat two hundred pairs on every matchup and never called it. Measured
afterwards, that run spent **324 pairs on matchups already decided** while four others were starved
by up to sixty-eight fold — one adjacent pair needed 13,528 and got 200. The formula was right; it
simply was not used. This module uses it.

**Two decisions, and they are different.**

*Which pairs play.* A rating model pools (§11.2.3), so the field does not need every pairing — but
which pairings exist still sets the error structure. The useful ones are between **neighbours in
rating order**. A lopsided series carries the *sign* of a gap and almost none of its magnitude:
`random` against a rung nine hundred Elo above it went 0-17-183 and left everything above the
anchor at ±50. Playing neighbours spends the budget where the likelihood is actually curved.

*How many pairs each gets.* From `pairs_needed`, off a short pilot that measures the two things the
formula wants — the edge and the split rate — rather than assuming them. Both vary enormously
across one field: in that same sweep the cheapest matchup needed 22 pairs and the dearest 13,528.

**Cheapest-first, deliberately.** When the budget cannot resolve everything, this resolves as *many
adjacent gaps as possible* rather than spreading thin and resolving none. The alternative — equal
shares — is what produced a sweep in which the entire cold end of the temperature curve came back
indistinguishable.

**An unresolvable pair is a result, not a failure.** Two policies whose pilot shows no edge at all
are not separated by more pairs; they are the same strength as far as this instrument can see, and
saying so is more useful than burning the budget to widen a confidence interval around zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from version_4.src.ladder.elo import REFERENCE, Ratings, fit, pairs_needed
from version_4.src.ladder.pairs import Series, play_series
from version_4.src.policy.policy import Policy

#: pairs per matchup in the pilot. Enough to estimate a split rate and the sign of an edge; too few
#: to resolve anything, which is the point — the pilot decides where the budget goes.
PILOT = 40

#: nothing gets more than this, however much the formula asks for. A matchup needing 13,528 pairs
#: would eat a whole run's budget to settle one gap, and reporting it unresolved is cheaper and
#: just as honest.
CAP = 4000

#: an edge this small is treated as no edge at all rather than as a tiny one
INDISTINGUISHABLE = 1e-9

#: most of the budget any single matchup may take.
#:
#: Found the hard way. Without it, cheapest-first poured 1,045 of 1,840 pairs into one matchup and
#: left every other link at pilot strength — and a pooled fit is only as good as its *weakest*
#: link, so concentrating the budget made almost every reported interval wider than the flat
#: allocation it replaced.
SHARE = 0.30


@dataclass(frozen=True, slots=True)
class Matchup:
    """One planned series, and why it was planned."""

    first: Policy
    second: Policy
    pairs: int
    need: int
    reason: str

    @property
    def names(self) -> tuple[str, str]:
        return self.first.name, self.second.name

    def __repr__(self) -> str:
        return (f'{self.first.name} vs {self.second.name}: {self.pairs} pairs '
                f'({self.reason}, formula wanted {self.need:,})')


@dataclass
class Plan:
    """What a budget buys, and what it does not."""

    play: list[Matchup] = field(default_factory=list)
    settled: list[Matchup] = field(default_factory=list)
    unresolvable: list[Matchup] = field(default_factory=list)
    starved: list[Matchup] = field(default_factory=list)

    @property
    def pairs(self) -> int:
        return sum(matchup.pairs for matchup in self.play)

    def report(self) -> str:
        lines = [f'{self.pairs:,} pairs over {len(self.play)} matchups']
        for label, group in (('settled by the pilot', self.settled),
                             ('no measurable edge', self.unresolvable),
                             ('capped, will stay unresolved', self.starved)):
            for matchup in group:
                lines.append(f'  {label}: {matchup.first.name} vs {matchup.second.name}'
                             f' (wanted {matchup.need:,})')
        return '\n'.join(lines)


def chain(policies: list[Policy]) -> list[tuple[Policy, Policy]]:
    """Neighbour to neighbour in the order given — the seed graph the pilot measures."""
    return list(zip(policies, policies[1:]))


def against(policies: list[Policy], focus: Policy) -> list[tuple[Policy, Policy]]:
    """
    Every policy linked **directly** to one baseline — a star rather than a chain.

    Which topology is right depends on the question, and getting that backwards costs more than
    any allocation rule. A chain of neighbours is what you want to *rank a field*: it puts the
    pairs where the likelihood is curved. But a question of the form "how does each of these
    compare to *that* one" is a star, and answering it off a chain infers the comparison through
    every intervening link and inherits all of their error.

    Measured: sizing a temperature sweep as a chain left the gap from greedy to `T=1/7` at ±47,
    where simply playing those two directly had given ±22 — worse despite the chain being the
    better-allocated run. So the caller names the comparisons that matter and gets them played.
    """
    return [(policy, focus) for policy in policies if policy.name != focus.name]


def neighbours(policies: list[Policy], ratings: Ratings,
               brace: bool = True) -> list[tuple[Policy, Policy]]:
    """
    Adjacent pairs in **rating** order, optionally braced with skip-one links.

    Ordering by measured strength rather than by the order someone listed the policies in is most
    of the value here: it is what stops the anchor being connected to something nine hundred Elo
    away. The braces — `i` against `i+2` — cost little and matter because a bare chain is the
    weakest connected graph there is, so its error accumulates end to end (§11.2.3).
    """
    by_name = {policy.name: policy for policy in policies}
    ordered = [by_name[name] for name in
               sorted(by_name, key=lambda name: -ratings.elo[ratings.index(name)])
               if name in by_name]
    links = list(zip(ordered, ordered[1:]))
    if brace:
        links += list(zip(ordered, ordered[2:]))
    return links


def plan(candidates, measured: dict[frozenset, Series], budget: int,
         pilot: int = PILOT, cap: int = CAP) -> Plan:
    """
    Turn pilot results into an allocation.

    Args:
        candidates: the matchups worth playing, as policy pairs.
        measured: what the pilot found, keyed by the two names.
        budget: pairs available beyond the pilot.

    Every matchup is sized from its own pilot, then the budget is spent **cheapest first** so that
    the greatest number of adjacent gaps end up resolved.
    """
    outcome = Plan()
    sized = []
    for first, second in candidates:
        row = measured.get(frozenset((first.name, second.name)))
        if row is None or not row.pairs:
            # An unmeasured matchup cannot be sized, and must never be given a placeholder need:
            # doing that once handed the run's whole remaining budget to a pair nobody had piloted.
            # `run` pilots every candidate before planning, so reaching here is a caller error.
            raise ValueError(
                f'{first.name} vs {second.name} was never piloted, so `pairs_needed` has no edge '
                f'or split rate to size it from')
        if abs(row.edge) < INDISTINGUISHABLE:
            outcome.unresolvable.append(Matchup(first, second, 0, 0, 'no edge'))
            continue
        need = pairs_needed(abs(row.edge), row.split_rate)
        if need <= row.pairs:
            outcome.settled.append(Matchup(first, second, 0, need, 'settled'))
            continue
        sized.append((need, Matchup(first, second, 0, need, 'sized')))

    remaining = budget
    ceiling = max(int(budget * SHARE), 1)
    for need, matchup in sorted(sized, key=lambda entry: entry[0]):
        full = need - pilot
        want = min(full, cap, ceiling, remaining)
        if want <= 0:
            outcome.starved.append(matchup)
            continue
        reason = 'sized' if want >= full else 'capped'
        outcome.play.append(Matchup(matchup.first, matchup.second, want, need, reason))
        # anything short of its full need will not resolve, and says so rather than being
        # quietly under-run — which is precisely the failure this module was written for
        if want < full:
            outcome.starved.append(matchup)
        remaining -= want
    return outcome


def run(policies: list[Policy], budget: int, pilot: int = PILOT, cap: int = CAP,
        seed: int = 0, brace: bool = True, focus: Policy = None,
        verbose: bool = True) -> tuple[Ratings, list[Series]]:
    """
    Pilot, plan, play, and fit — the whole run.

    Args:
        focus: when the run exists to compare everything against one baseline, name it. Those
            matchups are then played **directly** rather than inferred along the chain, which is
            worth more than any allocation rule when it is the comparison being reported.

    The pilot's games are kept and pooled with the sized ones, so nothing is thrown away: a pilot
    series and a sized series between the same two policies are one tally.
    """
    if not any(policy.name == REFERENCE for policy in policies):
        raise ValueError(
            f'the field has no {REFERENCE!r}, so ratings would have no fixed anchor and could not '
            f'be compared with any other run (§11.2.3)')

    tallies: dict[frozenset, Series] = {}

    def record(first, second, count, offset):
        key = frozenset((first.name, second.name))
        row = play_series(first, second, pairs=count, seed=seed + offset)
        held = tallies.get(key)
        if held is None or held.first == row.first:
            merged = row if held is None else Series(
                row.first, row.second, held.wins + row.wins,
                held.splits + row.splits, held.losses + row.losses)
        else:                                     # recorded from the other side; flip to match
            merged = Series(held.first, held.second, held.wins + row.losses,
                            held.splits + row.splits, held.losses + row.wins)
        tallies[key] = merged
        return row

    # Phase one: a chain through the order given, only to get a rough ordering.
    if verbose:
        print(f'pilot: {pilot} pairs over {len(policies) - 1} matchups', flush=True)
    for offset, (first, second) in enumerate(chain(policies)):
        row = record(first, second, pilot, offset)
        if verbose:
            print(f'  {row}', flush=True)

    # Phase two: reorder by measured strength, then pilot the neighbours that ordering proposes.
    # Sizing a matchup requires having played it, so the candidate set and the piloted set have to
    # be the same set — reordering makes them differ, and closing that gap is what this pass is.
    rough = fit(list(tallies.values()))
    candidates = neighbours(policies, rough, brace)
    if focus is not None:
        wanted = against(policies, focus)
        candidates += [link for link in wanted
                       if frozenset((link[0].name, link[1].name))
                       not in {frozenset((a.name, b.name)) for a, b in candidates}]
    fresh = [(a, b) for a, b in candidates
             if frozenset((a.name, b.name)) not in tallies]
    if fresh:
        if verbose:
            print(f'\nreordered: piloting {len(fresh)} further matchups', flush=True)
        for offset, (first, second) in enumerate(fresh):
            row = record(first, second, pilot, 500 + offset)
            if verbose:
                print(f'  {row}', flush=True)
        budget = max(budget - pilot * len(fresh), 0)

    proposal = plan(candidates, tallies, budget, pilot, cap)
    if verbose:
        print(f'\n{proposal.report()}\n', flush=True)

    for offset, matchup in enumerate(proposal.play):
        row = record(matchup.first, matchup.second, matchup.pairs, 1000 + offset)
        if verbose:
            print(f'  {row}   (wanted {matchup.need:,})', flush=True)

    return fit(list(tallies.values())), list(tallies.values())
