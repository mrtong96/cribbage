"""
The trained pegging model (DESIGN.md §5.5, §5.8, §10.1).

§5.5 defines plies 5 to 8 as a *fixed continuation*: what a hand yields "when both seats play the
tabular model to the end". This is that model. It is not the head's equilibrium solve -- the head is
CFR over a public tree (M10) -- and it is deliberately a weaker object, because a continuation only
has to be a fixed, reasonable policy for the window above it to be solved against.

**Every-visit Monte Carlo over information sets.** Play a hand; credit every decision in it with the
point differential from that decision to the end of the hand, from the acting seat's own view. The
policy is a softmax over the resulting action values.

**Knowingly not an equilibrium solver**, and version_4 said so in the same words. Self-play Monte
Carlo in an imperfect-information game converges to a fixed point that need not be an equilibrium
and can cycle; §5.7 keeps regret matching in scope for exactly this reason. So **the update rule is
one function** -- `credit` -- and nothing else here knows what the numbers mean. Replacing it is a
local change that touches neither the key, the table, nor the walk.

**What is model-specific lives here and nothing else does.** The key schema and the update rule are
this model's; the sort, the graded index, the action set and the softmax draw are not, and they sit
in `jit/` where the head will reach the same ones (§6.5, §6.6).

**The key is an `int64` from one declared layout**, and the holding rides in it as a *graded colex
index* rather than as unpacked ranks. §6.8 records this as the ply-1..4 finding applied where it
still works: a holding of any size is one dense number, so the field is 12 bits where version_4 spent
16 on four nibbles, and the whole key is 38 bits rather than 43.

**What the table cannot fix.** Coverage is a property of the key and the sampler, not of what a slot
holds -- training longer never reaches a key the sampler does not generate. So `train` reports its
load factor and its unvisited rate beside its throughput (§6.1's coverage contract).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numba import njit

from version_5.src.jit import dealing, isomorphism, play as kernel, table as store
from version_5.src.jit.cards import value_of
from version_5.src.jit.packing import layout, put_field
from version_5.src.jit.ranking import binomials, graded_index, graded_offsets
from version_5.src.jit.sorting import insertion_sort
from version_5.src.rules.play import of_rank
from version_5.src.rules.seats import Seat

#: cards of the pile kept in the key, most recent last. The largest single size lever in the key,
#: and the first thing to widen if coverage proves too thin.
PILE_TAIL = 4

#: The most of the table that may be filled, and **not a tuning knob**.
#:
#: Linear probing degrades gracefully until the table has no holes left, and then catastrophically:
#: with every slot taken, a missing key probes the whole capacity before `find`'s bound stops it.
#: Measured on this trainer at 2^19 slots -- 515,561 episodes a second at 90.9% load, **1,934 at
#: 100%**, a 267x collapse. Refusing to fill the last quarter keeps a miss at a few probes and turns
#: a cliff into a reported number (`Report.full`), which is what §6.1's coverage contract needs: a
#: table that silently stops learning is worse than one that says it is out of room.
MAX_LOAD = 0.75

#: nibble standing for "no card here" -- outside any rank range this project supports
ABSENT = 15

#: **The policy's own version, and it belongs in the digest.**
#:
#: `spec` keys an artifact to the episodes, temperature, seed and capacity a tail was trained
#: with -- none of which change when the *rule* for an unvisited information set changes. Bump
#: this whenever `decide` would lay a different card for the same table, or a boundary built
#: under one policy loads happily beside one built under another and the blend is a plausible
#: number rather than a crash (§6.7).
#:
#: 1: an unvisited set scored every action zero, which is a uniform draw.
#: 2: an unvisited set scores each lay by what it awards now (`award_score`).
POLICY = 2

#: The field widths, declared once. `layout` refuses a schema that does not fit, which matters
#: because a truncated key does not raise -- it *collides*, and returns another set's value.
WIDTHS = {
    'seat': 1,
    'count': 5,
    'holding': 12,
    **{f'tail{i}': 4 for i in range(PILE_TAIL)},
    'opponent': 3,
    'said_go': 1,
}
LAYOUT = layout(WIDTHS)

SEAT_AT, SEAT_W = LAYOUT['seat']
COUNT_AT, COUNT_W = LAYOUT['count']
HOLDING_AT, HOLDING_W = LAYOUT['holding']
TAIL_AT, TAIL_W = LAYOUT['tail0']
OPP_AT, OPP_W = LAYOUT['opponent']
GO_AT, GO_W = LAYOUT['said_go']


@njit(cache=True, inline='always')
def key_of(seat, holding, count, series, series_n, opponent, said_go):
    """
    Pack one information set. **The only place the layout is read** (§6.6).

    `series` is the ranks laid since the last reset; only the last `PILE_TAIL` enter the key, which
    is the abstraction §5.5 inherits from version_3 and the first thing to widen if coverage is thin.
    """
    word = np.int64(0)
    word = put_field(word, seat, SEAT_AT, SEAT_W)
    word = put_field(word, count, COUNT_AT, COUNT_W)
    word = put_field(word, holding, HOLDING_AT, HOLDING_W)
    kept = series_n if series_n < PILE_TAIL else PILE_TAIL
    for slot in range(PILE_TAIL):
        rank = series[series_n - kept + slot] if slot < kept else ABSENT
        word = put_field(word, rank, TAIL_AT + TAIL_W * slot, TAIL_W)
    word = put_field(word, opponent, OPP_AT, OPP_W)
    return put_field(word, said_go, GO_AT, GO_W)


@njit(cache=True, inline='always')
def credit(value, visits, slot, action, reward):
    """
    **The update rule, and the only thing that knows what the numbers mean.**

    An incremental mean: each visit moves the action value a shrinking step toward the differential
    that followed it. Isolated deliberately -- §5.7 keeps regret matching in scope, and swapping it
    in should not touch the key, the table or the episode walk.
    """
    visits[slot, action] += 1
    value[slot, action] += (reward - value[slot, action]) / visits[slot, action]


#: `decide` writes its answer into a few slots rather than returning a tuple, so a caller can keep
#: one small array and a kernel loop allocates nothing.
KEY, ACTION, SLOT, CARD, TIED, ACTS = 0, 1, 2, 3, 4, 5


@njit(cache=True, inline='always')
def decide(hands, series, state, rules, offsets, binom, keys, stamps, generation, value,
           held, acts, scores, weights, temperature, out, fallback):
    """
    **One decision by this model**, and the only place the policy is expressed.

    Writes the information set's key, the chosen action, the table slot it was read from (`-1` if
    the key was unknown) and the index in the hand of the card to lay. Returns `1` if the key was
    unvisited, so a caller can keep §6.1's coverage count.

    Factored out because the trainer is not the only thing that plays this model: §5.5's continuation
    plays it to the end from an arbitrary position, and if the two walked their own loops they would
    be two policies that happen to agree. A continuation that drifts from the trained policy makes
    the head's leaf values describe a game nobody plays, and nothing would report it.
    """
    seat = state[kernel.TURN]
    total = state[kernel.TOTAL]

    n_held = kernel.held_ranks(hands[seat], rules[kernel.SUITS], held)
    left = kernel.held_count(hands[1 - seat])
    n_acts = kernel.playable_ranks(hands[seat], total, rules, acts)

    word = key_of(seat, graded_index(held, n_held, offsets, binom), total,
                  series, state[kernel.SERIES_N], left, 0)
    slot = store.find(keys, stamps, generation, word)
    missed = 0
    if slot < 0:
        missed = 1
        # never seen: score each lay by what it pays now, rather than calling them all zero
        for a in range(n_acts):
            series[state[kernel.SERIES_N]] = acts[a]
            scores[a] = award_score(series, state[kernel.SERIES_N], total, acts[a],
                                    rules, fallback)
    else:
        for a in range(n_acts):
            scores[a] = value[slot, a]
    # two buffers, not one: `draw_softmax` writes cumulative weights as it reads the values, and
    # aliasing them would work only by accident of the index order
    action = dealing.draw_softmax(scores, n_acts, temperature, weights)

    wanted = acts[action]
    at = 0
    for i in range(hands.shape[1]):
        card = hands[seat, i]
        if card != kernel.EMPTY and card // rules[kernel.SUITS] == wanted:
            at = i
            break

    out[KEY] = word
    out[ACTION] = action
    out[SLOT] = slot if slot >= 0 else -1
    out[CARD] = at
    out[TIED] = tied_at(scores, n_acts, action)
    out[ACTS] = n_acts
    return missed


@njit(cache=True, inline='always')
def award_score(series, series_n, total, rank, rules, awards):
    """
    What laying `rank` awards right now: the fallback for an information set never visited.

    **The default was zero for every action**, which makes an unvisited set a uniform draw over
    the legal cards -- §9.8's `p-uniform`, measured 93 rating points below a rung that does nothing
    but take the points in front of it. Zero is not a neutral prior, it is the weakest policy in
    the field, applied exactly where the model knows least.

    Through `jit.play.award_for` and `jit.play.limit_points`, so this is §6.5's one implementation
    rather than a second copy of the scoring rule living in the trainer (`PlayerState.would_award`
    is the third caller and the differential test covers all of them). The go is absent for the
    same reason it is absent there: whether a series closes on one reads the opponent's holding.
    """
    after = total + value_of(rank, rules[kernel.COURT])
    n = kernel.award_for(series, series_n + 1, after, rank, rules, awards)
    got = 0.0
    for i in range(n):
        got += awards[i, kernel.POINTS]
    return got + kernel.limit_points(after, rules)


@njit(cache=True, inline='always')
def tied_at(scores, count, best):
    """
    How many actions share the top value -- **the size of the tie, not whether there is one**.

    A greedy policy asked for an argmax returns the first maximum, so a tie is resolved by the order
    ranks happen to be enumerated in. That is not a policy, it is an artifact of the enumerator, and
    it is not even neutral: it favours low ranks, which in cribbage means low cards. Callers that
    need what the model *does* rather than what the loop does divide by this.
    """
    top = scores[best]
    n = 0
    for i in range(count):
        if scores[i] == top:
            n += 1
    return n


@njit(cache=True, inline='always')
def keep_by(row, dealt, keep, suits, first, second, out):
    """
    Drop one card of each thrown rank from a sorted deal, and write the rest into `out`.

    **Ranks, not cards, and that is what makes a class index enough.** Two hands in one
    isomorphism class share a rank multiset, so the class fixes which ranks go to the crib even
    though it does not fix which cards -- and dropping by rank needs none of the suit relabelling
    `bulk.thrown_for` searches for.

    Returns how many were kept. Anything other than `keep` means the deal did not hold both
    thrown ranks, which cannot happen for a table built from this hand's own class and is why the
    caller treats a short answer as "fall back" rather than as an error.
    """
    n = 0
    for i in range(dealt):
        one = row[i]
        got = one // suits
        if first >= 0 and got == first:
            first = -1
        elif second >= 0 and got == second:
            second = -1
        elif n < keep:
            out[n] = one
            n += 1
    if first >= 0 or second >= 0:
        # a rank the deal does not hold. Reported rather than absorbed: keeping the first four
        # instead would train on a holding no rule chose, which is the thing this replaces
        return -1
    return n


@njit(cache=True)
def play_hand(deck, dealt, keep, rules, offsets, binom, keys, stamps, generation, value,
              cards, hands, series, state, awards, held, acts, scores, weights, trail,
              temperature, fallback, keeps, blend, ranks, row,
              iso_sizes, iso_offsets, iso_table, iso_scratch):
    """
    One hand of self-play, recording every decision. Returns `(decisions, unvisited, pone, dealer)`.

    `trail[i]` is `(key, action, seat, pone points so far, dealer points so far)`. The running
    totals are carried rather than the finals because a decision's reward is the differential *from
    there to the end*, which the caller differences once the hand is over.

    **The go is never chosen.** `jit.play` moves the turn only to a seat that can lay, so a seat
    asked to act always has an action and no policy has to know the rule.
    """
    dealing.deal(deck, dealt, cards)

    # **Which four of the six a seat keeps.** Uniformly at `blend` zero, which spends the budget on
    # holdings no policy would keep (§10.1); by `keeps` otherwise, which is a discard model's own
    # throw table indexed by hand class. A *mixture* rather than a switch, because the boundary
    # enumerates every keep pair including ones no discard would make, and a tail trained purely
    # on-distribution would meet the fallback across most of the sweep.
    for seat in range(2):
        modelled = False
        if blend > 0.0 and np.random.random() < blend:
            for i in range(dealt):
                row[i] = cards[seat, i]
            insertion_sort(row, dealt)
            at = isomorphism.index_of(row, dealt, rules[kernel.SUITS], ranks,
                                      iso_sizes, iso_offsets, iso_table, iso_scratch)
            if 0 <= at < keeps.shape[1]:
                n = keep_by(row, dealt, keep, rules[kernel.SUITS],
                            keeps[seat, at, 0], keeps[seat, at, 1], hands[seat])
                if n == keep:
                    for i in range(keep, hands.shape[1]):
                        hands[seat, i] = kernel.EMPTY
                    modelled = True
        if not modelled:
            for i in range(hands.shape[1]):
                hands[seat, i] = cards[seat, i] if i < keep else kernel.EMPTY
        insertion_sort(hands[seat], keep)

    kernel.restart(series, state)

    pone = 0
    dealer = 0
    steps = 0
    unvisited = 0

    choice = np.zeros(6, dtype=np.int64)
    while not kernel.spent(hands):
        seat = state[kernel.TURN]
        unvisited += decide(hands, series, state, rules, offsets, binom, keys, stamps,
                            generation, value, held, acts, scores, weights, temperature,
                            choice, fallback)

        trail[steps, 0] = choice[KEY]
        trail[steps, 1] = choice[ACTION]
        trail[steps, 2] = seat
        trail[steps, 3] = pone
        trail[steps, 4] = dealer
        # The slot this decision already probed, so the credit pass does not probe again. Only a
        # *found* slot is reusable: an entry never moves or is deleted within a generation, so a
        # non-negative slot stays valid. An insertion point does not -- an earlier credit in this
        # same episode may have taken it -- so those are re-found and stored as -1.
        trail[steps, 5] = choice[SLOT]
        steps += 1

        got = kernel.lay(hands, series, state, choice[CARD], rules, awards)
        for k in range(got):
            if awards[k, kernel.SEAT] == 0:
                pone += awards[k, kernel.POINTS]
            else:
                dealer += awards[k, kernel.POINTS]

    return steps, unvisited, pone, dealer


@njit(cache=True)
def train_kernel(episodes, deck, dealt, keep, rules, offsets, binom, keys, stamps, generation,
                 value, visits, cards, hands, series, state, awards, held, acts, scores,
                 weights, trail, temperature, live, ceiling, fallback, keeps, blend, ranks,
                 row, iso_sizes, iso_offsets, iso_table, iso_scratch):
    """
    Run `episodes` hands and credit every decision. Returns `(decisions, unvisited, stored, full)`.

    A key absent from the table is **inserted** here rather than skipped, which is what turns the
    coverage number into a statement about the sampler: after training, an unvisited key is one the
    sampler never generated, not one the trainer declined to store.
    """
    decisions = 0
    unvisited = 0
    stored = 0
    full = 0

    for _ in range(episodes):
        steps, missed, pone, dealer = play_hand(
            deck, dealt, keep, rules, offsets, binom, keys, stamps, generation, value,
            cards, hands, series, state, awards, held, acts, scores, weights, trail,
            temperature, fallback, keeps, blend, ranks, row,
            iso_sizes, iso_offsets, iso_table, iso_scratch)
        decisions += steps
        unvisited += missed

        for i in range(steps):
            word = trail[i, 0]
            action = trail[i, 1]
            seat = trail[i, 2]
            mine = pone - trail[i, 3] if seat == 0 else dealer - trail[i, 4]
            theirs = dealer - trail[i, 4] if seat == 0 else pone - trail[i, 3]

            slot = trail[i, 5]
            if slot < 0:
                found = store.find(keys, stamps, generation, word)
                if found >= 0:
                    slot = found          # an earlier credit this episode inserted it
                else:
                    at = ~found
                    if at >= keys.shape[0] or live >= ceiling:
                        full += 1
                        continue
                    keys[at] = word
                    stamps[at] = generation
                    for a in range(value.shape[1]):
                        value[at, a] = 0.0
                        visits[at, a] = 0
                    slot = at
                    stored += 1
                    live += 1
            credit(value, visits, slot, action, mine - theirs)

    return decisions, unvisited, stored, full, live


@dataclass(frozen=True, slots=True)
class Report:
    """What a training run did, in the shape §6.1's coverage contract asks for."""

    episodes: int
    decisions: int
    seconds: float
    keys: int
    capacity: int
    unvisited: int
    full: int

    @property
    def rate(self) -> float:
        """Episodes a second -- the throughput M8 is accepted on measuring rather than assuming."""
        return self.episodes / self.seconds if self.seconds else 0.0

    @property
    def load(self) -> float:
        return self.keys / self.capacity if self.capacity else 0.0

    @property
    def miss(self) -> float:
        """The share of decisions that landed on a key the table had not seen."""
        return self.unvisited / self.decisions if self.decisions else 0.0

    def __repr__(self) -> str:
        return (f'<{self.episodes:,} episodes in {self.seconds:.2f}s, {self.rate:,.0f}/s; '
                f'{self.keys:,} keys at {self.load:.1%} load, {self.miss:.1%} unvisited>')


class Tabular:
    """
    The trained model: the table, the scratch a run needs, and the two verbs §6.1 asks for.

    **One object that trains and serves**, because §6.1 merged `Policy` and `Serving`: a bot is the
    thing that gets trained, served, rated and measured for coverage, and version_4 needed a factory
    per rung to assemble one from its parts.
    """

    __slots__ = ('size', 'capacity', 'generation', 'keys', 'stamps', 'value', 'visits',
                 'live', '_rules', '_offsets', '_binom', '_deck', '_scratch', '_iso')

    #: The default capacity, **measured rather than guessed.** At the standard size, 2^22 slots
    #: carry 2.4 million episodes to 6.4% unvisited with no key refused, and 2^23 produces an
    #: identical coverage curve at half the load -- so the larger table buys nothing and costs 64 MB
    #: a worker. 2^20 is too small: it overflows at 800,000 episodes, declining 540,547 keys.
    #:
    #: Above 2^22 the limit is the sampler and the budget, not the table. Coverage was still falling
    #: 0.9% per 400,000 episodes when the measurement stopped, and at ~740,000 episodes a second
    #: that budget costs about three seconds -- so the way to better coverage here is a longer run
    #: or a narrower key (§9.1), not a bigger table and not a faster kernel.
    #:
    #: **That conclusion is conditional on the budget, and the budget has since moved.** Re-measured
    #: at 6M episodes: 2^22 refuses 388,244 keys and leaves 3.90% of warm decisions unvisited, while
    #: 2^23 refuses none and leaves 3.07%. At 2.4M episodes the two are still identical to the key,
    #: so the original measurement stands where it was taken. Past the load ceiling more episodes
    #: make coverage *worse* -- 12M episodes refuses 2,373,775 keys and comes back to 4.31% -- so a
    #: budget and a capacity have to be raised together or not at all.
    CAPACITY = 1 << 22

    def __init__(self, size, capacity: int = CAPACITY):
        self.size = size
        self.keys, _, self.stamps = store.make(capacity)
        self.capacity = capacity
        #: the generation the live entries carry. `store.clear` bumps it, emptying in O(1)
        self.generation = 1
        #: Entries live in this generation, tracked rather than rescanned: `store.occupied` walks
        #: the whole capacity, and the guard below has to consult this on every insertion.
        self.live = 0
        self.value = np.zeros((capacity, size.kept), dtype=np.float32)
        self.visits = np.zeros((capacity, size.kept), dtype=np.int32)

        self._rules = kernel.rules_of(size)
        self._offsets = np.asarray(graded_offsets(size.ranks, size.kept))
        self._binom = np.asarray(binomials(size.ranks + size.kept + 2, size.kept + 2))
        self._deck = dealing.fresh(size)
        self._scratch = self._buffers()
        #: the isomorphism layout a modelled keep is looked up through, built once
        sizes, offsets, _, layout_table = isomorphism.tables(size.dealt, size.suits, size.ranks)
        self._iso = (sizes, offsets, layout_table,
                     np.zeros((6, max(size.suits * size.ranks, size.ranks + size.suits)),
                              dtype=np.int64))

    def _buffers(self) -> tuple:
        """Everything a run writes into, allocated once so the kernel loop allocates nothing."""
        size = self.size
        return (
            np.zeros((2, size.dealt), dtype=np.int64),                  # cards
            np.full((2, size.kept), kernel.EMPTY, dtype=np.int64),      # hands
            np.full(2 * size.kept, kernel.EMPTY, dtype=np.int64),       # series
            np.zeros(kernel.STATE_SLOTS, dtype=np.int64),               # state
            np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64),           # awards
            np.zeros(size.kept, dtype=np.int64),                        # held
            np.zeros(size.kept, dtype=np.int64),                        # acts
            np.zeros(size.kept, dtype=np.float64),                      # scores
            np.zeros(size.kept, dtype=np.float64),                      # weights
            np.zeros((2 * size.kept + 2, 6), dtype=np.int64),           # trail
            # scratch for the unvisited-set fallback, separate from `awards` because that one
            # holds the awards a lay actually made and this one prices lays never made
            np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64),           # fallback
            np.zeros(size.dealt, dtype=np.int64),                       # row: the sorted deal
        )

    @property
    def stored(self) -> int:
        """
        How many keys the table holds, by rescanning.

        `live` is the same number, tracked. This exists to *check* it: a counter that drifts from
        the table it describes would make the load guard silently wrong, and a guard that is wrong
        in the permissive direction restores the 267x cliff it exists to prevent.
        """
        return int(store.occupied(self.stamps, self.generation))

    def train(self, episodes: int, temperature: float = 1.0, seed: int | None = None,
              keeps=None, blend: float = 0.0) -> Report:
        """
        Self-play for `episodes` hands, and report what it cost and what it covered.

        **The throughput is measured, not asserted** -- which is what M8 is accepted on, and what
        §6.8's discipline asks for: an optimization whose saving is not measured before and after is
        a guess.

        `keeps` is a discard model's thrown ranks by hand class and seat, `(2, classes, thrown)`,
        and `blend` how often to keep by it rather than uniformly. Zero reproduces every run made
        before this existed, which is why it is the default rather than a better number.
        """
        if blend > 0.0 and keeps is None:
            raise ValueError('a blend above zero needs a keep table to blend toward')
        table = (np.zeros((2, 1, self.size.thrown), dtype=np.int64) if keeps is None
                 else np.ascontiguousarray(keeps, dtype=np.int64))
        if seed is not None:
            dealing.seed(seed)
        ceiling = int(self.capacity * MAX_LOAD)
        began = time.perf_counter()
        decisions, unvisited, _, full, live = train_kernel(
            episodes, self._deck, self.size.dealt, self.size.kept, self._rules,
            self._offsets, self._binom, self.keys, self.stamps, self.generation,
            self.value, self.visits, *self._scratch[:-2], temperature, self.live, ceiling,
            self._scratch[-2], table, float(blend), self.size.ranks, self._scratch[-1],
            *self._iso)
        seconds = time.perf_counter() - began
        self.live = int(live)
        return Report(episodes, int(decisions), seconds, self.live, self.capacity,
                      int(unvisited), int(full))

    def forget(self) -> None:
        """Empty the table in O(1) by moving to the next generation (§6.6)."""
        self.generation = store.clear(self.generation)
        self.live = 0

    def act(self, view, temperature: float = 0.0, draw: float | None = None) -> int:
        """
        The card this model would lay from a `PlayerState`, greedy by default (§6.1).

        Serving goes through the same key and the same action set the trainer used. That is the
        point of building it this way: §6.1 records version_4's opening head keyed on the lay record
        *sorted* rather than in play order, and silently failing to key 7.3% of in-window decisions.
        Here there is one `key_of`, and both callers reach it.

        `draw` is a uniform from the caller's own stream. **It matters more than it looks.** Without
        it this reaches for the compiled global stream -- which is the same one `dealing.shuffle`
        deals from, so a served bot's decisions advance the dealer and the next hand comes out
        different. Two runs that differ only in how the *opponent* plays then get different cards,
        which silently unpairs any comparison built on holding the deal fixed (§9.2). Defaulted to
        the global stream because the trainer's compiled loop legitimately uses it.
        """
        legal = view.legal
        if not legal:
            raise ValueError('asked to act with no legal card')

        # **Every piece of the key comes from the same kernel the trainer used.** Deriving the
        # holding or the action set in Python here would be two descriptions of one abstraction, and
        # they do not have to disagree loudly to be wrong: a served bot that orders its actions
        # differently plays a different card for the same stored value, and one that ranks its
        # holding differently looks up another set's entry. §6.1 records version_4 losing 7.3% of
        # in-window decisions to exactly this, with nothing about the games looking wrong.
        row = np.full(self.size.kept, kernel.EMPTY, dtype=np.int64)
        for i, card in enumerate(view.held):
            row[i] = card
        insertion_sort(row, len(view.held))

        ranks = np.zeros(self.size.kept, dtype=np.int64)
        n_held = kernel.held_ranks(row, self.size.suits, ranks)
        options = np.zeros(self.size.kept, dtype=np.int64)
        n_acts = kernel.playable_ranks(row, view.total, self._rules, options)
        if n_acts == 0:
            raise ValueError('asked to act with no legal card')

        # one slot past the laid ranks, so a candidate can be written in to be priced
        series = np.zeros(2 * self.size.kept + 2, dtype=np.int64)
        for i, one in enumerate(view.laid):
            series[i] = one
        word = int(key_of(0 if view.seat is Seat.PONE else 1,
                          int(graded_index(ranks, n_held, self._offsets, self._binom)),
                          view.total, series, len(view.laid), view.opponent_cards, 0))

        slot = int(store.find(self.keys, self.stamps, self.generation, word))
        if slot < 0:
            scratch = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
            scores = np.zeros(n_acts, dtype=np.float64)
            for a in range(n_acts):
                series[len(view.laid)] = options[a]
                scores[a] = award_score(series, len(view.laid), view.total,
                                        int(options[a]), self._rules, scratch)
            buffer = np.zeros(n_acts, dtype=np.float64)
            pick = (dealing.draw_softmax(scores, n_acts, temperature, buffer) if draw is None
                    else dealing.draw_softmax_at(scores, n_acts, temperature, buffer, draw))
            wanted = int(options[pick])
        else:
            scores = np.zeros(n_acts, dtype=np.float64)
            for a in range(n_acts):
                scores[a] = self.value[slot, a]
            buffer = np.zeros(n_acts, dtype=np.float64)
            pick = (dealing.draw_softmax(scores, n_acts, temperature, buffer) if draw is None
                    else dealing.draw_softmax_at(scores, n_acts, temperature, buffer, draw))
            wanted = int(options[pick])

        got = of_rank(legal, wanted, self.size)
        return legal[0] if got is None else got

    def preferred(self, view) -> tuple[int, ...]:
        """
        Every legal card this model rates equal-best, not just the one `act` happens to return.

        **A tie is not a decision.** `act` takes an argmax and so returns the first maximum, which
        resolves a tie by the order ranks are enumerated in -- measured at 31.6% of tail decisions,
        and biased toward low ranks. Anything that needs what the model *believes* rather than what
        the loop returns has to see the whole tied set: §5.5's continuation averages over it, because
        the continuation is an expectation.
        """
        legal = view.legal
        if not legal:
            raise ValueError('asked to act with no legal card')

        row = np.full(self.size.kept, kernel.EMPTY, dtype=np.int64)
        for i, card in enumerate(view.held):
            row[i] = card
        insertion_sort(row, len(view.held))
        ranks = np.zeros(self.size.kept, dtype=np.int64)
        n_held = kernel.held_ranks(row, self.size.suits, ranks)
        options = np.zeros(self.size.kept, dtype=np.int64)
        n_acts = kernel.playable_ranks(row, view.total, self._rules, options)

        # one slot past the laid ranks, so a candidate can be written in to be priced
        series = np.zeros(2 * self.size.kept + 2, dtype=np.int64)
        for i, one in enumerate(view.laid):
            series[i] = one
        word = int(key_of(0 if view.seat is Seat.PONE else 1,
                          int(graded_index(ranks, n_held, self._offsets, self._binom)),
                          view.total, series, len(view.laid), view.opponent_cards, 0))
        slot = int(store.find(self.keys, self.stamps, self.generation, word))

        if slot < 0:
            # never visited: price each lay by what it pays now rather than calling them all zero,
            # which is a uniform draw and the weakest policy in S9.8's field
            scratch = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
            scores = []
            for a in range(n_acts):
                series[len(view.laid)] = options[a]
                scores.append(float(award_score(series, len(view.laid), view.total,
                                                int(options[a]), self._rules, scratch)))
        else:
            scores = [float(self.value[slot, a]) for a in range(n_acts)]
        best = max(scores)
        wanted = [int(options[a]) for a in range(n_acts) if scores[a] == best]

        # **One card per tied rank, not every tied card.** Two cards of a rank are the same move --
        # §3.2 reads no suit, so laying either reaches the same position. Returning both would make
        # a mixture over them count that move twice and weight the rank by how many of it a seat
        # happens to hold.
        out = []
        for rank in wanted:
            got = of_rank(legal, rank, self.size)
            if got is not None:
                out.append(got)
        return tuple(out)

    def __repr__(self) -> str:
        return f'<Tabular {self.live:,}/{self.capacity:,} keys, {self.size.ranks} ranks>'
