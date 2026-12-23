"""
Features for a pegging policy (DESIGN.md §6.8.1a, §6.8.4).

§6.8 promised that `info_key` generalizes to `features(state, action) -> vector`, with the
tabular key as the degenerate one-hot case. This is that function, and the 23 enumerated
candidates behind it.

**Leakage is prevented by construction, not by testing.** §6.8.3 requires every feature to be
computable from the acting player's information set, and warns that a clairvoyant feature looks
excellent in training while making δ₂ meaningless. Rather than check that property feature by
feature — where the next contributor's feature is the one that escapes — every feature reads a
`PegView`, which is built once by `view_of` and physically cannot hold the opponent's cards. The
guard is then a single assertion about `view_of`, and a feature that wanted to cheat would have
to change the view to do it.

**Groups switch by name, and split by what they depend on.** Two families:

* `GROUPS` — **self-contained**. Computable from the rules and what has been played, so they
  work with nothing but a hand. Every cribbage heuristic anyone would write by hand lives here.
* `PRIOR_GROUPS` — **dependent on stage 1's discard statistics**. These need `keep_dist` to say
  what the opponent is *likely* holding, which no amount of staring at the current trick can
  supply.

The split is the organizing principle rather than a packaging detail. Kept apart, the ablation
answers a question worth asking: *what does knowing the discard prior actually buy over playing
the cards in front of you?* Several quantities appear in both families on purpose — the risk of
leaving a count, measured first against "four of each rank exist, minus what I can see" and then
against what an opponent who discarded well would really keep. Mixed together, the answer would
be unrecoverable.

The dependency is also made impossible to forget: asking for a prior group without supplying a
prior raises rather than silently returning zeros, because a feature that quietly degrades to a
constant is one that shows up as "the prior does not help".
"""
import functools
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, SEATS, other
from version_3.src.stage2_pegging.policy import PILE_TAIL

NUM_RANKS = cards.NUM_RANKS
#: pip values as a plain tuple, not an array. Every feature works on three or four cards, and at
#: that size numpy is *slower* than python by about thirty times — `np.mean` on three elements
#: costs 1.17 us against 0.04 us for `sum()/len()`. Profiling δ₂ for a feature-based policy put
#: 62% of the whole search inside these functions, almost all of it numpy call overhead on
#: arrays with three entries in them.
VALUES = tuple(int(v) for v in cards.VALUES)
MAX_COUNT = pegging.MAX_COUNT

#: how many three-card runs contain each rank. Runs do not wrap, so A and K sit in one apiece
#: against three for the middle ranks — the reason a queen is a more run-proof card to save than
#: a ten (§6.8.1a feature 11).
RUNS_THROUGH = tuple(float(min(10, r) - max(0, r - 2) + 1) for r in range(NUM_RANKS))

#: the counts from which no single card scores on the count alone, and 20 is the top of it —
#: the highest count from which 31 is unreachable (§6.8.1a feature 4)
SAFE_BAND = (15, 20)


@dataclass(frozen=True)
class PegView:
    """
    Everything the acting player is entitled to know, and nothing else.

    Built by `view_of`. There is no field here that could hold the opponent's hidden cards, so
    a feature reading this view cannot leak however it is written.
    """
    seat: int                        # the pegging role of the actor
    count: int
    pile: tuple                      # the current count's cards, cleared at each reset
    my_ranks: tuple                  # what I still hold
    #: §9.4.3's flush signal for *my own* hand. Carried as the bucket rather than as suited
    #: cards because that is the form both callers already have: training draws it from
    #: `p_flush` (it has no suits at all) and serving computes it from the real four. Taking
    #: suits here would work only on one of those paths.
    my_flush: int
    their_cards_left: int
    their_said_go: bool              # they have passed at the *current* count
    their_shown: tuple               # every rank they have played this hand
    my_shown: tuple                  # every rank I have played this hand
    #: the highest count at which they have ever said go, or None. A go at count c proves they
    #: hold nothing of value <= 31 - c — a hard constraint, not a statistic (§6.8.1a feature 14)
    go_bound: int = None
    is_last_count: bool = False

    # These depend only on the view, but every feature group wants them and a group runs once
    # per legal action. `cached_property` writes into the instance dict, which a frozen
    # dataclass permits — only `__setattr__` on declared fields is blocked.

    @functools.cached_property
    def legal(self) -> list:
        headroom = MAX_COUNT - self.count
        out = []
        for rank in sorted(self.my_ranks):
            if VALUES[rank] <= headroom and (not out or out[-1] != rank):
                out.append(int(rank))
        return out

    @functools.cached_property
    def seen(self) -> tuple:
        """Rank counts I can account for: my own cards plus everything played."""
        counts = [0] * NUM_RANKS
        for rank in self.my_ranks:
            counts[rank] += 1
        for rank in self.their_shown:
            counts[rank] += 1
        for rank in self.my_shown:
            counts[rank] += 1
        return tuple(counts)

    @functools.cached_property
    def unseen(self) -> tuple:
        """
        How many of each rank could still be in their hand or the deck.

        This is the blocker correction the heuristics never apply: `simple` prices every risk
        against a fixed "sixteen ten-cards exist" when the real figure is knowable and often
        much smaller (§6.8.1a feature 15).
        """
        return tuple(4 - count if count < 4 else 0 for count in self.seen)

    @functools.cached_property
    def unseen_total(self) -> float:
        return float(sum(self.unseen)) or 1.0


def view_of(hand: pegging.PeggingHand, flush_bucket: int = 0, history=()) -> PegView:
    """
    The acting seat's view of a live hand.

    The one place hidden information could enter, and therefore the one place the leakage guard
    has to check. `hand.hands[other(seat)]` is read only for its **length**, which is public.
    """
    seat = hand.to_act
    them = other(seat)
    history = tuple(history) if history else tuple(getattr(hand, 'history', ()))

    their_shown, my_shown, go_bound = [], [], None
    for entry in history:
        if entry.rank is None:
            # a go: they could not play at the count that stood when it was awarded. The award
            # goes to the *other* seat, so a go recorded for us bounds them.
            if entry.seat == seat and entry.reason is pegging.PegReason.GO:
                go_bound = entry.count_after if go_bound is None else max(go_bound,
                                                                         entry.count_after)
            continue
        (their_shown if entry.seat == them else my_shown).append(int(entry.rank))

    if hand.said_go(them):
        go_bound = hand.count if go_bound is None else max(go_bound, hand.count)

    return PegView(
        seat=seat,
        count=hand.count,
        pile=tuple(int(r) for r in hand.pile[-PILE_TAIL:]),
        my_ranks=tuple(sorted(int(r) for r in hand.hands[seat])),
        my_flush=int(flush_bucket),
        their_cards_left=len(hand.hands[them]),
        their_said_go=bool(hand.said_go(them)),
        their_shown=tuple(their_shown),
        my_shown=tuple(my_shown),
        go_bound=go_bound,
        is_last_count=len(hand.hands[seat]) + len(hand.hands[them]) <= 1,
    )


# --------------------------------------------------------------------------------------
# the groups. Each returns (names, values) for one (view, action).
# --------------------------------------------------------------------------------------

def _reaches(ranks, target: int) -> int:
    """How many distinct ranks in `ranks` hit `target` exactly."""
    return len({r for r in ranks if VALUES[r] == target})


def _subset_sums(values) -> set:
    """Every total reachable from a subset of `values`. Four cards, so this is 16 additions."""
    totals = {0}
    for value in values:
        totals |= {total + int(value) for total in totals}
    return totals


def group_count(view: PegView, action: int) -> tuple:
    """Reachability and danger — where the scoring actually lives (§6.8.1a 1-6)."""
    after = view.count + VALUES[action]
    remaining = list(view.my_ranks)
    remaining.remove(action)
    values = [VALUES[rank] for rank in remaining]

    to_fifteen, to_thirtyone = 15 - after, MAX_COUNT - after
    totals = _subset_sums(values)
    return (
        ('count_after', float(after)),
        ('to_fifteen', float(abs(to_fifteen))),
        ('to_thirtyone', float(to_thirtyone)),
        ('legal_plays', float(len(view.legal))),
        # can I follow up to 15 or 31 with a single card, and with how many
        ('can_make_fifteen', float(_reaches(remaining, to_fifteen) > 0)),
        ('cards_making_fifteen', float(_reaches(remaining, to_fifteen))),
        ('can_make_thirtyone', float(_reaches(remaining, to_thirtyone) > 0)),
        # the count I hand over, bucketed by what a ten-card does to it
        ('leaves_danger', float(after == 5 or after == 21)),
        ('leaves_safe_band', float(SAFE_BAND[0] <= after <= SAFE_BAND[1])),
        ('leaves_twenty', float(after == 20)),
        # graded go pressure rather than one flat bonus above 26
        ('go_pressure', float(max(0, after - 21)) / 10.0),
        ('leaves_thirtyone', float(after == MAX_COUNT)),
        # a subset of what I keep summing to 11 is what takes 31 after two ten-cards
        ('magic_eleven', float(11 in totals)),
        ('reachable_totals', float(len(totals)) / 16.0),
    )


def group_shape(view: PegView, action: int) -> tuple:
    """My remaining cards, count-independent (§6.8.1a 7-12)."""
    remaining = list(view.my_ranks)
    remaining.remove(action)
    counts = [0] * NUM_RANKS
    for rank in remaining:
        counts[rank] += 1
    values = [VALUES[rank] for rank in remaining]

    adjacent = gapped = 0
    for index, first in enumerate(remaining):
        for second in remaining[index + 1:]:
            gap = first - second if first > second else second - first
            if gap == 1:
                adjacent += 1
            elif gap == 2:
                gapped += 1

    held = len(remaining)
    return (
        ('held_fives', float(counts[4])),
        ('held_ten_cards', float(counts[9] + counts[10] + counts[11] + counts[12])),
        ('held_low', float(counts[0] + counts[1])),      # aces and deuces escape near 31
        ('holds_pair', float(any(count >= 2 for count in counts))),
        ('holds_triple', float(any(count >= 3 for count in counts))),
        # adjacency gives two completing replies to a gap-of-2's one, so it is worth ~twice
        ('run_adjacent', float(adjacent)),
        ('run_gapped', float(gapped)),
        ('value_min', min(values) / 10.0 if values else 0.0),
        ('value_max', max(values) / 10.0 if values else 0.0),
        ('value_mean', (sum(values) / held) / 10.0 if held else 0.0),
        # runs do not wrap: saving a run-proof card beats saving a middle rank
        ('played_run_exposure', RUNS_THROUGH[action] / 3.0),
        ('kept_run_exposure',
         (sum(RUNS_THROUGH[rank] for rank in remaining) / held) / 3.0 if held else 0.0),
        ('cards_left', float(held)),
    )


def group_inference(view: PegView, action: int) -> tuple:
    """What their play has told me (§6.8.1a 13-18) — the group §9.4.4 says matters most."""
    unseen = view.unseen
    total_unseen = view.unseen_total
    after = view.count + VALUES[action]

    # how many unseen cards punish the count I am leaving
    to_fifteen, to_thirtyone = 15 - after, MAX_COUNT - after
    punish = 0
    for rank in range(NUM_RANKS):
        value = VALUES[rank]
        if value == to_fifteen or value == to_thirtyone:
            punish += unseen[rank]

    # runs they could complete against the tail I am leaving
    tail = list(view.pile[-2:]) + [action]
    run_risk = 0
    for rank in range(NUM_RANKS):
        window = sorted(tail + [rank])
        if len(set(window)) == len(window) and window[-1] - window[0] == len(window) - 1:
            run_risk += unseen[rank]

    # a go bounds every card they hold
    bound = 0.0 if view.go_bound is None else float(MAX_COUNT - view.go_bound)
    return (
        ('their_cards_left', float(view.their_cards_left)),
        ('their_said_go', float(view.their_said_go)),
        ('go_bound_value', bound / 10.0),
        ('go_bounded', float(view.go_bound is not None)),
        ('their_shown_fives', float(view.their_shown.count(4))),
        ('their_shown_ten_cards', float(sum(1 for r in view.their_shown if r >= 9))),
        # "four of each rank exist, less what I can see" — the naive count. `PRIOR_GROUPS`
        # recomputes these against what the opponent is actually likely to have kept.
        ('naive_punish', punish / total_unseen),
        ('naive_pair_back', unseen[action] / total_unseen),
        ('naive_run_risk', run_risk / total_unseen),
        ('naive_unseen_fives', unseen[4] / 4.0),
        ('naive_unseen_ten_cards',
         (unseen[9] + unseen[10] + unseen[11] + unseen[12]) / 16.0),
        ('my_flush', float(view.my_flush)),
    )



def group_situational(view: PegView, action: int) -> tuple:
    """Seat, tempo, and the named situations (§6.8.1a 19-21)."""
    remaining = list(view.my_ranks)
    remaining.remove(action)
    # Colvert's rule: they are down to two, showing no ten-card, and I hold a five
    no_ten_shown = not any(r >= 9 for r in view.their_shown)
    return (
        ('is_dealer', float(view.seat == DEALER)),
        ('is_last_count', float(view.is_last_count)),
        ('colvert', float(view.their_cards_left == 2 and no_ten_shown
                          and 4 in view.my_ranks)),
        ('playing_the_five', float(action == 4)),
        # a two-on-one: more of their cards than mine on the coming series
        ('two_on_one', float(view.their_cards_left > len(remaining))),
        ('tempo', float(view.their_cards_left - len(remaining))),
    )


# --------------------------------------------------------------------------------------
# the prior-dependent family: what stage 1 knows that the trick in front of you does not
# --------------------------------------------------------------------------------------

@dataclass
class DiscardPrior:
    """
    What the opponent is likely still holding, from stage 1's `keep_dist`.

    The naive features count "four of each rank exist, less what I can see" and so treat every
    unseen rank alike. An opponent's hand is not a uniform draw from the unseen cards — it is a
    *chosen* keep, and the choosing is exactly what stage 1 solved. Fives survive the discard far
    more often than kings, and by very different margins for the two seats.

    So this conditions `keep_dist` on everything legally known — the ranks I hold, the ranks
    either of us has played — and returns the expected number of each rank *still in their hand*.
    It is the same conditioning §5.2 already does for discards and §6.7 does for the belief tree,
    applied to a feature.
    """
    keep_dist: np.ndarray            # (1820, 2)

    def __post_init__(self):
        self.keep_dist = np.asarray(self.keep_dist, dtype=np.float64)
        self.combo_counts = cards.RANK_COMBO_COUNTS.astype(np.float64)   # (1820, 13)

    def expected_ranks(self, view: 'PegView') -> np.ndarray:
        """
        E[count of each rank remaining in their hand], given everything I can see.

        A keep is feasible only if it *contains* what they have already played and if it does
        not need cards I hold or have watched go by. Weighting the survivors by `keep_dist` and
        subtracting what they have played leaves what is still in their hand.
        """
        them = other(view.seat)
        played = np.zeros(NUM_RANKS, dtype=np.float64)
        for rank in view.their_shown:
            played[rank] += 1
        blocked = np.zeros(NUM_RANKS, dtype=np.float64)
        for rank in view.my_ranks + view.my_shown:
            blocked[rank] += 1

        contains = (self.combo_counts >= played).all(axis=1)
        feasible = (self.combo_counts + blocked <= 4).all(axis=1)
        weights = self.keep_dist[:, them] * contains * feasible
        total = weights.sum()
        if total <= 0:                      # nothing consistent: fall back to the naive count
            return np.asarray(view.unseen, dtype=np.float64) * (
                view.their_cards_left / 46.0)

        expected = (weights @ self.combo_counts) / total
        return np.maximum(expected - played, 0.0)


def group_prior(view: PegView, action: int, prior: DiscardPrior) -> tuple:
    """
    The naive risks, recomputed against what they are actually likely to hold (§6.8.1a 15).

    Deliberately mirrors the `naive_*` features one for one so the ablation reads as a direct
    comparison rather than as two unrelated bundles.
    """
    expected = prior.expected_ranks(view)
    held = max(float(view.their_cards_left), 1e-9)
    after = view.count + int(VALUES[action])
    to_fifteen, to_thirtyone = 15 - after, MAX_COUNT - after

    punish = sum(expected[r] for r in range(NUM_RANKS)
                 if VALUES[r] in (to_fifteen, to_thirtyone))
    tail = list(view.pile[-2:]) + [action]
    run_risk = 0.0
    for rank in range(NUM_RANKS):
        window = sorted(tail + [rank])
        if len(set(window)) == len(window) and window[-1] - window[0] == len(window) - 1:
            run_risk += expected[rank]

    return (
        ('prior_punish', float(punish) / held),
        ('prior_pair_back', float(expected[action]) / held),
        ('prior_run_risk', float(run_risk) / held),
        ('prior_fives', float(expected[4])),
        ('prior_ten_cards', float(expected[9:].sum())),
        ('prior_low_cards', float(expected[:4].sum())),
        # how sharply their holding differs from an even spread over what is unseen
        ('prior_concentration', float(np.max(expected)) / held),
    )


#: groups needing stage 1's discard statistics. Kept apart from `GROUPS` so the ablation can
#: price the prior itself (§6.8.3).
PRIOR_GROUPS = {
    'prior': group_prior,
}


#: how many of one rank can exist, and therefore how wide the per-rank encoding is
RANK_LEVELS = 5


def _rank_block(name: str, counts) -> tuple:
    """
    One 5x13 block: a column per rank, one-hot over how many there are (0 to 4).

    The matrix as a whole is multi-hot — thirteen entries set, one per rank.
    """
    out = []
    for rank in range(NUM_RANKS):
        count = counts[rank] if counts[rank] < RANK_LEVELS else RANK_LEVELS - 1
        for level in range(RANK_LEVELS):
            out.append((f'{name}_{cards.RANKS[rank]}_{level}', 1.0 if count == level else 0.0))
    return tuple(out)


def _counts_of(ranks) -> list:
    counts = [0] * NUM_RANKS
    for rank in ranks:
        counts[rank] += 1
    return counts


#: Per-rank identity, split three ways so the ablation can price each separately.
#:
#: Every other group is an *aggregate* — how many fives, how many ten-cards, the mean pip value
#: — which is the wrong shape for a game whose rules are about specific ranks. "Holds a pair"
#: cannot say that a pair of fives plays differently from a pair of kings; "held_ten_cards"
#: cannot say that a jack completes runs a king cannot. A model given only summaries has to
#: rediscover rank identity from features that threw it away.
#:
#: The two *played* blocks are kept apart on purpose. They look alike and mean different things:
#: cards I have played tell me nothing I did not already know and matter only as blockers, while
#: cards they have played are evidence about what they kept. Merged, no ablation could tell
#: which of those two jobs the block was doing.


def group_cards_played_mine(view: PegView, action: int) -> tuple:
    """Ranks I have played, including the one under consideration — blockers I always knew."""
    counts = _counts_of(view.my_shown)
    counts[action] += 1
    return _rank_block('mine', counts)


def group_cards_played_theirs(view: PegView, action: int) -> tuple:
    """Ranks they have played: blockers *and* evidence about the rest of their hand."""
    return _rank_block('theirs', _counts_of(view.their_shown))


def group_cards_keep(view: PegView, action: int) -> tuple:
    """What I would still hold — the cards the rest of the hand has to be played from."""
    remaining = list(view.my_ranks)
    remaining.remove(action)
    return _rank_block('keep', _counts_of(remaining))


#: every self-contained group, by the name the ablation switches on
GROUPS = {
    'count': group_count,
    'shape': group_shape,
    'inference': group_inference,
    'situational': group_situational,
    'cards_played_mine': group_cards_played_mine,
    'cards_played_theirs': group_cards_played_theirs,
    'cards_keep': group_cards_keep,
}

#: the groups the JIT kernel covers, and therefore the fast default. The per-rank blocks below
#: are experimental and opt-in: they quadruple the vector, so making them default would quietly
#: turn the kernel off for every model that did not ask for them.
KERNEL_GROUPS = ('count', 'shape', 'inference', 'situational')

#: the per-rank identity blocks, off by default until the ablation says they earn their place
CARD_GROUPS = ('cards_played_mine', 'cards_played_theirs', 'cards_keep')

DEFAULT_GROUPS = KERNEL_GROUPS


@dataclass(frozen=True)
class FeatureSet:
    """
    A selection of groups, and the vector they produce for one `(view, action)`.

    Ablation is `FeatureSet(groups=..., prior_groups=...)` and nothing else, which keeps
    §6.8.3's "add one group at a time and delete what does not move δ₂" a one-line change.
    """
    groups: tuple = DEFAULT_GROUPS
    #: groups needing stage 1's discard statistics. Off by default: the self-contained set is
    #: the baseline the prior has to beat.
    prior_groups: tuple = ()
    prior: object = None

    def __post_init__(self):
        unknown = [name for name in self.groups if name not in GROUPS]
        if unknown:
            raise ValueError(f'unknown feature groups {unknown}; have {sorted(GROUPS)}')
        unknown = [name for name in self.prior_groups if name not in PRIOR_GROUPS]
        if unknown:
            raise ValueError(
                f'unknown prior groups {unknown}; have {sorted(PRIOR_GROUPS)}')
        if self.prior_groups and self.prior is None:
            # silently returning zeros here would show up in the ablation as "the prior does
            # not help", which is the one conclusion this must never manufacture
            raise ValueError(
                f'prior groups {list(self.prior_groups)} need a DiscardPrior; pass prior=...'
            )

    def pairs(self, view: PegView, action: int) -> tuple:
        out = ()
        for name in self.groups:
            out = out + GROUPS[name](view, int(action))
        for name in self.prior_groups:
            out = out + PRIOR_GROUPS[name](view, int(action), self.prior)
        return out

    def __call__(self, view: PegView, action: int) -> np.ndarray:
        return np.array([value for _, value in self.pairs(view, action)], dtype=np.float64)

    @property
    def names(self) -> list:
        blank = PegView(seat=DEALER, count=0, pile=(), my_ranks=(0, 1, 2, 3), my_flush=0,
                        their_cards_left=4, their_said_go=False, their_shown=(), my_shown=())
        return [name for name, _ in self.pairs(blank, 0)]

    @property
    def size(self) -> int:
        return len(self.names)

    @property
    def needs_prior(self) -> bool:
        return bool(self.prior_groups)

    def matrix(self, view: PegView, legal) -> np.ndarray:
        """One row per legal action, in the order given — the shape a linear model wants."""
        return np.stack([self(view, action) for action in legal]) if legal \
            else np.zeros((0, self.size))
