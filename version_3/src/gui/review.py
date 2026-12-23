"""
Move review: every decision priced in EV, with the regret of what was actually chosen
(DESIGN.md §12.2, §12.3).

Goal 4 wants a trainer, and a trainer is exactly a regret report: for each decision, what the
options were worth, what was picked, and what that cost. Stage 1 already computes the discard
side of this for all 15 options (§5.6's `DiscardServer`), so the discard reviewer is a thin
adapter over it. The pegging side reads the learned Q, with §6.7's belief tree available for an
exact second opinion.

**Two things this module exists to stop the UI from doing.**

*Overclaiming.* §12.3 is blunt about it: the advice inherits every approximation in §9.4, and a
regret of 0.05 points is noise rather than a mistake. So a review never hands out a bare number.
It carries a `Severity` bucket, an `approximate` flag, and — for pegging — the visit count the Q
estimate rests on, because a difference between two Q values each averaged over four visits is
not a finding. `caveats()` turns those into sentences the renderer is expected to show.

*Mixing up two scales.* Discard EV is the expected value of the whole hand, in points; pegging Q
is a pegging differential, also in points. The *levels* are not comparable and must never be
summed — but the **regrets** are, since both are "points given up against the best available
option here", and that is the only quantity `GameReview` totals.
"""
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from version_3.src.core import cards
from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES, SEATS, Roles, other
from version_3.src.stage1_discard.serving import DiscardAdvice, DiscardServer
from version_3.src.stage2_pegging.policy import InfoKey, ValuedPolicy, serving_key

#: §12.3's buckets. Below `NOISE` a difference is not a mistake and must not be shown as one;
#: the boundary is set from the noise floor of the tables themselves — δ₁ converges to ~0.002
#: and the peg_ev sampling error is a few hundredths, so anything under a tenth of a point is
#: inside the solver's own uncertainty.
NOISE = 0.10
SLIGHT = 0.50

#: Below this many *real* observations a learned Q value is mostly the heuristic prior it was
#: seeded with, so differences between two such values are not evidence. `TabularPolicy.support`
#: reports observations with the prior's pseudo-counts already removed.
LOW_SUPPORT = 30.0

#: Per-observation spread of a pegging return, in points, used to turn an observation count
#: into a standard error.
#:
#: **Measured, not assumed.** Over 153,000 returns from 30,000 episodes, the spread *within* a
#: single (key, action) — which is what a Q estimate averages over, and therefore the only
#: relevant one — has median 2.24 and mean 2.29. The marginal spread across all decisions is
#: 3.11, but most of that gap is variation between different positions, which is signal rather
#: than noise; using it would call real findings thin. It drifts down through the hand (3.1 at
#: the lead, 2.0 by the sixth play) as less of the hand remains to vary, which one constant
#: cannot capture — 2.3 sits at the middle of that range.
#:
#: This was 4.0 by guess, which inflated every standard error by ~1.8x and so demanded ~3.2x the
#: evidence in variance terms. Two-point errors were being called guesses.
RETURN_SIGMA = 2.3

#: How many standard errors a gap must clear before it is called an error rather than a guess.
CONFIDENCE = 2.0


def standard_error(*supports: float) -> float:
    """
    The standard error of a difference between mean returns with these visit counts.

    Zero when every count is infinite, which is the discard case: those EVs come from the tables
    rather than from sampling, so they carry no visit noise and the evidence test is vacuous.
    """
    variance = 0.0
    for support in supports:
        if support == float('inf'):
            continue
        variance += RETURN_SIGMA ** 2 / max(support, 1.0)
    return float(np.sqrt(variance))


class Severity(Enum):
    FINE = 'fine'
    SLIGHT = 'slight'
    ERROR = 'clear error'

    @staticmethod
    def of(regret: float, stderr: float = 0.0) -> 'Severity':
        """
        Bucket a regret, refusing to call it an error without the evidence to say so.

        The size test alone is not enough, and measuring proved it: ranking logged decisions by
        raw regret surfaced a list on which *every* one of the top twenty rested on fewer than
        30 visits, and 69% of all "clear error" calls did. Unvisited keys sit at the heuristic
        prior, so two of them differ by whatever the prior happened to say — which produces
        enormous regrets that are pure noise, and puts them at the top of exactly the list a
        learner would read first.

        So a gap must be both large *and* larger than the noise in the estimate of it. A thin
        gap is still reported — it may well be a mistake — but as `SLIGHT`, which does not
        assert the player was wrong.
        """
        if regret < NOISE:
            return Severity.FINE
        if regret < SLIGHT or regret < CONFIDENCE * stderr:
            return Severity.SLIGHT
        return Severity.ERROR


class MoveKind(Enum):
    DISCARD = 'discard'
    PLAY = 'play'


@dataclass(frozen=True)
class Snapshot:
    """
    Enough of the position to redraw it later (§12.2).

    A review says what the options were worth; a *replay* of a mistake has to put the reader back
    in front of the position they were worth it in. That means keeping the cards held and the
    pile as it stood — neither of which can be recovered from the review afterwards, because the
    hand has moved on by the time anyone reads the catalogue.
    """
    hand: tuple = ()          # cards held then: six for a discard, whatever is left for a play
    history: tuple = ()       # the pegging so far; empty for a discard
    count: int = 0
    is_dealer: bool = False


@dataclass(frozen=True)
class Option:
    """One available action, priced."""
    action: object                 # a (card, card) pair for discards, a rank for plays
    label: str                     # how to show it
    ev: float
    regret: float                  # best_ev − ev; 0 for the best option
    breakdown: dict = None         # discards only: hand / crib / heels / peg
    support: float = float('inf')  # pegging only: visits behind this Q estimate


@dataclass
class MoveReview:
    """
    One decision, with every option priced and the chosen one located among them.

    This is the same per-decision quantity δ₁ and δ₂ aggregate (§4.2), which is why the trainer,
    the debugger and the gap measurement can share one code path.
    """
    kind: MoveKind
    #: the board seat that made this decision — fixed for a player while the deal alternates.
    #: `session.ReviewingPlayer` stamps it; an advisor building a review from a `PlayContext`
    #: alone can only see `hand.to_act`, which is the **role**.
    seat: int
    hand_no: int
    options: list           # best first
    chosen: object
    #: the action taken, or `None` while the decision is still open — a prompt shows the same
    #: priced options as a review, it just has no choice in it yet
    source: str             # which machine produced the numbers
    approximate: bool       # §12.3: must the UI mark this as an estimate?
    context: str = ''       # a human-readable position, for replay listings
    snapshot: Snapshot = None   # the position itself, for replaying the decision

    @property
    def best(self) -> Option:
        return self.options[0]

    @property
    def decided(self) -> bool:
        return self.chosen is not None

    @property
    def chosen_option(self) -> Option:
        if not self.decided:
            return None
        for option in self.options:
            if option.action == self.chosen:
                return option
        raise ValueError(f'{self.chosen!r} is not among the {len(self.options)} options priced')

    @property
    def regret(self) -> float:
        """Points given up. Zero while the decision is still open — nothing is lost yet."""
        option = self.chosen_option
        return 0.0 if option is None else option.regret

    @property
    def stderr(self) -> float:
        """Noise in the regret estimate: the two Q means being differenced each carry some."""
        chosen = self.chosen_option
        return standard_error(self.best.support,
                              self.best.support if chosen is None else chosen.support)

    @property
    def severity(self) -> Severity:
        return Severity.of(self.regret, self.stderr)

    @property
    def well_evidenced(self) -> bool:
        """Is the gap bigger than the noise in the estimate of it?"""
        return self.regret >= CONFIDENCE * self.stderr

    @property
    def confident_regret(self) -> float:
        """
        A lower bound on the regret: what is left after allowing for the noise in it.

        This, not the raw regret, is what a "your worst moves" list must be ranked by. Ranking
        by the raw number puts the least-supported estimates on top — they are the ones free to
        be extreme — so the first thing a learner reads is the thing the model knows least
        about. Subtracting the error bar reverses that ordering.
        """
        return max(0.0, self.regret - CONFIDENCE * self.stderr)

    @property
    def role(self) -> int:
        """Whether this decision was made holding the deal — from the position, not the seat."""
        if self.snapshot is None:
            return None
        return DEALER if self.snapshot.is_dealer else NON_DEALER

    @property
    def role_name(self) -> str:
        return '' if self.role is None else SEAT_NAMES[self.role]

    @property
    def is_best(self) -> bool:
        return self.decided and (self.chosen_option is self.options[0] or self.regret <= 0.0)

    def caveats(self) -> list[str]:
        """
        What the renderer is obliged to say alongside the number (§12.3).

        Returned rather than printed so every renderer shows the same ones.
        """
        notes = []
        if self.decided and self.severity is Severity.FINE and self.regret > 0.0:
            notes.append(f'{self.regret:.3f} is inside the solver\'s own noise — not a mistake')
        if self.approximate:
            notes.append(f'approximate: {self.source} cannot see the play history (§9.4.4)')
        if self.kind is MoveKind.PLAY and not self.decided:
            notes.append('all advice is endgame-blind (§9.4.10)')
        if (self.kind is MoveKind.PLAY and self.decided
                and self.chosen_option.support < LOW_SUPPORT):
            notes.append(
                f'thin support: {self.chosen_option.support:.0f} visits behind this estimate'
            )
        if self.regret >= SLIGHT and not self.well_evidenced:
            notes.append(
                f'not called an error: the {self.regret:.2f} gap is inside '
                f'{CONFIDENCE:.0f}x its own standard error ({self.stderr:.2f})'
            )
        return notes

    def visible_options(self, limit: int = 4) -> list:
        """
        The top `limit` options, **always including the one actually chosen**.

        A truncated list that drops the chosen move is worse than useless to a learner: it shows
        what was available and hides what was done, so the one line the reader is looking for is
        the one missing. When the choice falls outside the top few it is appended, which also
        makes how far down it landed visible.
        """
        shown = self.options[:limit]
        if self.decided and all(option.action != self.chosen for option in shown):
            shown = shown + [self.chosen_option]
        return shown

    def describe(self, limit: int = 4) -> str:
        who = f'seat {self.seat}' + (f' as {self.role_name}' if self.role_name else '')
        head = (f'{who} {self.kind.value}: {self.chosen_option.label} '
                f'({self.severity.value}, gave up {self.regret:.3f})')
        if self.is_best:
            head = f'{who} {self.kind.value}: {self.chosen_option.label} (best)'
        lines = [head]
        for option in self.visible_options(limit):
            mark = '>' if option.action == self.chosen else ' '
            lines.append(f'   {mark} {option.label:<14s} ev {option.ev:+7.3f}  '
                         f'regret {option.regret:5.3f}')
        lines += [f'   note: {note}' for note in self.caveats()]
        return '\n'.join(lines)


# --------------------------------------------------------------------------------------
# advisors: one per decision type
# --------------------------------------------------------------------------------------

class DiscardAdvisor:
    """Stage 1 already prices all 15 discards; this only reshapes them (§12.2)."""

    def __init__(self, server: DiscardServer):
        self.server = server

    def review(self, context, chosen=None, hand_no: int = 0) -> MoveReview:
        advice = self.server.advise(context.hand, context.is_dealer)
        return self.from_advice(advice, chosen, context.is_dealer, hand_no)

    @staticmethod
    def from_advice(advice: DiscardAdvice, chosen, is_dealer: bool,
                    hand_no: int = 0) -> MoveReview:
        options = [
            Option(
                action=tuple(sorted(option.discard)),
                label=cards.format_cards(option.discard),
                ev=option.ev,
                regret=option.regret,
                breakdown={'hand': option.hand_ev, 'crib': option.crib_ev,
                           'heels': option.heels_ev, 'peg': option.peg_ev},
            )
            for option in advice.options
        ]
        return MoveReview(
            snapshot=Snapshot(hand=tuple(int(c) for c in advice.hand), is_dealer=is_dealer),
            kind=MoveKind.DISCARD,
            seat=DEALER if is_dealer else NON_DEALER,
            hand_no=hand_no,
            options=options,
            chosen=None if chosen is None else tuple(sorted(int(c) for c in chosen)),
            source='stage 1 solution',
            # the discard EVs are exact given the tables; only `peg_ev` inside them is sampled
            approximate=False,
            context=f'{cards.format_cards(advice.hand)} '
                    f'({"dealer" if is_dealer else "non-dealer"})',
        )


class PeggingAdvisor:
    """
    Prices the legal plays from a policy that can value them (§12.2's fast path).

    Marked approximate without exception: §9.4.4's information set drops the play history, so
    two genuinely different positions can share a key and therefore a recommendation. The
    `support` on each option is the observation count behind it, which is the difference between
    a learned value and the prior it started from.

    Takes any `ValuedPolicy`, not a `TabularPolicy` — milestone 11 exists to put other models
    here, and this used to reach into `policy.counts` directly, which is a tabular internal that
    means nothing to a network.
    """

    def __init__(self, policy):
        if not isinstance(policy, ValuedPolicy):
            raise TypeError(
                f'{type(policy).__name__} can play but cannot price its options, so it cannot '
                'be reviewed. A policy must give `action_values` in points of pegging '
                'differential to be advised from — see `ValuedPolicy`.'
            )
        self.policy = policy

    def review(self, context, chosen: int = None, hand_no: int = 0) -> MoveReview:
        legal = context.legal_plays()
        key = serving_key(context.hand, context.own_cards)
        values = np.asarray(self.policy.action_values(key, context.hand, legal), dtype=float)
        counts = self._support(key, legal)
        best = float(values.max())

        options = [
            Option(
                action=int(rank),
                label=f'{cards.RANKS[rank]} (count {context.hand.count + min(rank + 1, 10)})',
                ev=float(value),
                regret=best - float(value),
                support=float(count),
            )
            for rank, value, count in zip(legal, values, counts)
        ]
        options.sort(key=lambda option: option.ev, reverse=True)
        return MoveReview(
            snapshot=Snapshot(
                hand=self._still_held(context),
                history=tuple(context.hand.history),
                count=context.hand.count,
                is_dealer=context.hand.to_act == DEALER,
            ),
            kind=MoveKind.PLAY,
            seat=context.hand.to_act,
            hand_no=hand_no,
            options=options,
            chosen=None if chosen is None else int(chosen),
            source='learned Q',
            approximate=True,
            context=f'count {context.hand.count}, '
                    f'pile {cards.format_cards([]) if not context.hand.pile else "".join(cards.RANKS[r] for r in context.hand.pile)}',
        )

    @staticmethod
    def _still_held(context) -> tuple:
        """
        The suited cards this seat has not played yet.

        `own_cards` is the whole four it kept, so the ones already down have to come off it. The
        history names them exactly (`driver` records the card, not just the rank), which is why
        this does not have to guess by rank and risk removing the wrong one of a pair.
        """
        seat = context.hand.to_act
        played = {entry.card for entry in context.hand.history
                  if entry.seat == seat and entry.card is not None}
        return tuple(card for card in context.own_cards if card not in played)

    def _support(self, key: InfoKey, legal: list[int]) -> np.ndarray:
        return np.asarray(self.policy.support(key, legal), dtype=float)


# --------------------------------------------------------------------------------------
# aggregation: what a trainer actually shows after the game
# --------------------------------------------------------------------------------------

@dataclass
class GameReview:
    """
    §12.2's headline: *"you gave up 4.2 EV points this game — 2.1 in discards, 2.1 in pegging"*.

    A straight sum of per-move regrets, kept per seat. Summing regret across the two scales is
    legitimate in a way that summing EV is not: every term is points forfeited relative to the
    best action in that same position.
    """
    moves: list = field(default_factory=list)

    def record(self, review: MoveReview) -> MoveReview:
        self.moves.append(review)
        return review

    def for_seat(self, seat: int) -> list:
        return [move for move in self.moves if move.seat == seat]

    def regret(self, seat: int, kind: MoveKind = None) -> float:
        return sum(move.regret for move in self.for_seat(seat)
                   if kind is None or move.kind is kind)

    def counted_regret(self, seat: int, kind: MoveKind = None) -> float:
        """
        Regret with the noise bucket dropped.

        The honest headline number: summing hundreds of sub-noise regrets produces a large total
        out of rounding, which would tell a learner they blundered all game when they did not.
        """
        return sum(move.regret for move in self.for_seat(seat)
                   if (kind is None or move.kind is kind) and move.severity is not Severity.FINE)

    def worst(self, seat: int, limit: int = 3) -> list:
        """The biggest giveaways, ranked by `confident_regret` rather than raw regret."""
        ranked = sorted(self.for_seat(seat), key=lambda move: move.confident_regret,
                        reverse=True)
        return [move for move in ranked if move.severity is not Severity.FINE][:limit]

    def mistakes(self, seat: int) -> int:
        return sum(1 for move in self.for_seat(seat) if move.severity is not Severity.FINE)

    def describe(self, seat: int) -> str:
        discards = self.counted_regret(seat, MoveKind.DISCARD)
        plays = self.counted_regret(seat, MoveKind.PLAY)
        decisions = len(self.for_seat(seat))
        lines = [
            f'seat {seat}: gave up {discards + plays:.2f} points over {decisions} '
            f'decisions — {discards:.2f} in discards, {plays:.2f} in pegging '
            f'({self.mistakes(seat)} above noise)',
        ]
        worst = self.worst(seat)
        if worst:
            lines.append('  worst:')
            lines += [f'    {move.describe(limit=2)}'.replace('\n', '\n    ') for move in worst]
        return '\n'.join(lines)


# --------------------------------------------------------------------------------------
# the per-hand summary a player reads between hands
# --------------------------------------------------------------------------------------

#: the phases of a hand, in the order the rules award them (mirrors `driver`'s reason strings)
PHASES = ('heels', 'peg', 'show', 'crib')
PHASE_NAMES = {'heels': 'his heels', 'peg': 'pegging', 'show': 'the show', 'crib': 'the crib'}


@dataclass
class HandSummary:
    """
    Everything about one finished hand, in one object.

    Points are split by phase and by **role** rather than by seat, which is the useful axis: only
    the dealer scores the crib and his heels, and the non-dealer shows first, so a breakdown
    indexed by seat mixes two structurally different distributions as the deal alternates.

    It carries the pegging history and the hand's reviews as well, so that a renderer needs one
    argument rather than a tuple of loosely related ones. That is not tidiness: `(summary,
    history)` threaded through five call sites is an invitation to pass a summary from one hand
    beside the history of another, and nothing would catch it — the picture would simply be of a
    hand that never happened.
    """
    dealer: int
    by_phase: dict                  # role -> {phase: points}
    totals: dict                    # role -> points this hand
    running: dict                   # role -> board score after the hand
    starter: int
    keeps: dict                     # role -> the four kept cards
    crib: tuple
    history: tuple = ()             # the pegging, across count resets
    reviews: tuple = ()             # the decisions made in this hand, if they were priced

    @property
    def pegged(self) -> dict:
        """Pegging points by role, from the history rather than re-derived."""
        rows = peg_timeline(self.history)
        return rows[-1]['running'] if rows else {role: 0 for role in SEATS}

    def mistakes(self, seat: int = None) -> list:
        worst = [move for move in self.reviews
                 if move.severity is not Severity.FINE
                 and (seat is None or move.seat == seat)]
        return sorted(worst, key=lambda move: move.confident_regret, reverse=True)

    @staticmethod
    def of(result, scores=None, reviews=()) -> 'HandSummary':
        dealer = result.dealer
        roles = Roles(dealer=dealer)
        by_phase = {role: dict.fromkeys(PHASES, 0) for role in SEATS}
        for seat, points, reason in result.events:
            by_phase[roles.role_of(seat)][reason] += points

        totals = {role: sum(phases.values()) for role, phases in by_phase.items()}
        running = (roles.by_role({seat: int(scores[seat]) for seat in SEATS})
                   if scores is not None else {role: None for role in SEATS})
        return HandSummary(
            dealer=dealer, by_phase=by_phase, totals=totals, running=running,
            starter=result.dealt[2],
            keeps=roles.by_role({seat: result.keeps[seat] for seat in SEATS}),
            crib=tuple(result.crib),
            history=tuple(result.history),
            reviews=tuple(reviews),
        )

    def describe(self) -> str:
        head = (f'hand summary — cut {cards.format_cards([self.starter])}, '
                f'seat {self.dealer} dealt')
        rows = [head,
                f'  {"":<12s}{"his heels":>10s}{"pegging":>9s}{"the show":>10s}'
                f'{"the crib":>10s}{"total":>8s}']
        for role in (DEALER, NON_DEALER):
            phases = self.by_phase[role]
            running = ('' if self.running[role] is None
                       else f'   (board {self.running[role]})')
            rows.append(
                f'  {SEAT_NAMES[role]:<12s}'
                f'{phases["heels"]:>10d}{phases["peg"]:>9d}{phases["show"]:>10d}'
                f'{phases["crib"]:>10d}{self.totals[role]:>8d}{running}'
            )
        rows.append(f'  kept: dealer {cards.format_cards(self.keeps[DEALER])}, '
                    f'non-dealer {cards.format_cards(self.keeps[NON_DEALER])}, '
                    f'crib {cards.format_cards(self.crib)}')
        return '\n'.join(rows)


def peg_timeline(history) -> list:
    """
    The pegging history as display rows, with a running total per role.

    The engine clears the pile on every 31 and every go, because the rules only score against
    the current count. A person reading the hand back wants all of it, so this walks the kept
    history instead and marks where each new count started.
    """
    rows, running = [], {role: 0 for role in SEATS}
    for entry in history:
        running[entry.seat] += entry.points
        rows.append({
            'seat': entry.seat,
            'card': cards.RANKS[entry.rank] if entry.rank is not None else None,
            'count': entry.count_after,
            'points': entry.points,
            'reason': entry.reason.name.lower().replace('_', ' ') if entry.reason else '',
            'starts_count': entry.starts_count,
            'running': dict(running),
        })
    return rows
