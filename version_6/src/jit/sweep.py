"""
One ply-5 leaf's whole value matrix, in a single kernel call (DESIGN.md §4.1a, §8's M9).

The head needs, per leaf, the value of the tail for every `(mover class, opponent class)` pair.
Doing that a cell at a time through `model/ply5.py` is three orders of magnitude slower, and almost
all of what it repeats is one decision: the cells of a leaf share it.

**Three cards remain at a ply-5 leaf, so at most one seat ever chooses.** That is why the window
ends here (§4.1a) -- a ply-4 boundary leaves both seats holding two, which is a signalling game
needing mixed strategies, and a ply-5 one does not. Two of the three shapes hold no decision at
all and are a straight `exact_pair` sweep; `(2, 1)` holds one.

**The belief is always over a single card**, whichever shape it is: whoever chooses is guessing at
one opponent card and never at a holding. So `w_one` is the only distribution these take.

**The objective comes in as a table and reaches inside** (§4.3a). `utility[pone, dealer]` ranks
outcomes and `base0`/`base1` carry what the public record already paid, because the mover's lay is
chosen *here* -- a kernel maximising points optimises the wrong thing the moment `W` is not affine,
and no amount of converting the answer afterwards repairs it.

**Beliefs and objectives arrive from the caller and are not derived here.** That is §4.2 and §4.3,
and it is also what makes this checkable: `tests/jit/test_five.py` drives `model/ply5.py` with the
same weights and demands the same matrix, which it could not do if the kernel invented either.
"""
import numpy as np
from numba import njit, prange

from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing
from version_6.src.jit import line as packing
from version_6.src.jit import play as kernel
from version_6.src.jit import tail

@njit(cache=True)
def _deal(mover, mine, n_mine, theirs, n_theirs, suits, hands):
    """
    Concrete cards for two rank multisets, with no card falling in both hands.

    The value reads only ranks, so any cards of those ranks serve -- but the same card twice is a
    position that cannot occur and the kernel would score it anyway. The mover takes suits from the
    bottom and the opponent from the top, which cannot meet while the two hold `suits` cards of a
    rank between them.
    """
    for i in range(hands.shape[1]):
        hands[0, i] = tariff.EMPTY
        hands[1, i] = tariff.EMPTY
    for i in range(n_mine):
        seen = 0
        for j in range(i):
            if mine[j] == mine[i]:
                seen += 1
        hands[mover, i] = mine[i] * suits + seen
    for i in range(n_theirs):
        seen = 0
        for j in range(i):
            if theirs[j] == theirs[i]:
                seen += 1
        hands[1 - mover, i] = theirs[i] * suits + (suits - 1 - seen)


#: how many cards a ply-5 leaf leaves between the two seats (§4.1a). It is the whole reason the
#: tail is exact given the belief: three cards split only as `(2,1)`, `(1,2)` or `(3,0)`, so at
#: most one seat still chooses. Everything keyed to that -- this module's tables, and the three
#: stores `model/boundary.py` dispatches on -- is keyed to **this** rather than to a literal, and
#: `boundary.Tabulated` refuses a window whose leaves are any other width (§4.3n)
TAIL_CARDS = 3


def tables_of(size):
    """
    The rank multiset of each class, for every holding size a ply-5 leaf puts in play.

    Read off `indexing.holdings` rather than enumerated again, so the order here *is* the rung's
    order by construction.
    """
    out = []
    for held in range(1, TAIL_CARDS + 1):
        rows = np.full((indexing.count(size, indexing.PEGGING, held), held), -1, dtype=np.int64)
        for at, holding in enumerate(indexing.holdings(size, indexing.PEGGING, held)):
            if holding is not None:
                rows[at] = sorted(card // size.suits for card in holding)
        out.append(rows)
    return out[0], out[1], out[2]


@njit(cache=True)
def _plant(mover, mine, n_mine, theirs, n_theirs, series0, state0, rules, hands, series, state):
    """Deal two holdings of any sizes and restore the leaf's public state."""
    _deal(mover, mine, n_mine, theirs, n_theirs, rules[tariff.SUITS], hands)
    for i in range(series.shape[0]):
        series[i] = series0[i]
    for i in range(state.shape[0]):
        state[i] = state0[i]


def scratch_five(size):
    """Working space for a ply-5 leaf. Allocated once and reused by every leaf in a pass."""
    one = indexing.count(size, indexing.PEGGING, 1)
    two = indexing.count(size, indexing.PEGGING, 2)
    three = indexing.count(size, indexing.PEGGING, 3)
    return (np.zeros((2, size.kept), dtype=np.int64),
            np.zeros(2 * size.kept, dtype=np.int64),
            np.zeros(kernel.STATE_SLOTS, dtype=np.int64),
            np.zeros((tariff.MAX_AWARDS, 3), dtype=np.int64),
            np.zeros((size.ranks, size.ranks, one), dtype=np.float64),
            np.zeros((two, one), dtype=np.float64),
            np.zeros(one, dtype=np.bool_),
            np.zeros(two, dtype=np.bool_),
            np.zeros(three, dtype=np.bool_),
            np.zeros(2, dtype=np.int64))


@njit(cache=True)
def _held_line(mover, mine, n_mine, theirs, n_theirs, series0, state0, rules, utility,
               base0, base1, need0, need1, pair, hands, series, state,
               sh, ss, sst, acts, tblock, gained, banked, best, mark):
    """What a position nobody still has a choice in is worth, under `utility`."""
    _plant(mover, mine, n_mine, theirs, n_theirs, series0, state0, rules, hands, series, state)
    return tail.exact_pair(hands, series, state, rules, utility, base0, base1, need0, need1,
                           pair,
                           sh, ss, sst, acts, tblock, gained, banked, best, mark)


@njit(cache=True)
def _rows21(ranks1, ranks2, series0, state0, rules, utility, base0, base1, need0, need1,
            w_one, out, ok,
            under, alt, pair, hands, series, state, block,
            sh, ss, sst, acts, tblock, gained, banked, best, mark):
    """
    A ply-5 leaf whose mover holds **two** cards against one. `out[mover class][opponent class]`.

    **One decision and nothing below it.** The mover picks a rank; after that each seat holds a
    single card and every line is forced, which is `exact_pair`'s precondition exactly.

    The lay's own award is handed on as a base rather than added afterwards, because **a utility is
    not a sum**: `W(a + b)` is not `W(a) + W(b)` once the objective stops being affine. The same
    reason carries the go through as a base when the reset hands the lead back.
    """
    suits = rules[tariff.SUITS]
    nranks = rules[tariff.RANKS]
    mover = state0[kernel.TURN]
    bigger = mover == 0
    small = ranks1.shape[0]
    mine = np.empty(2, dtype=np.int64)
    paid = np.empty(2, dtype=np.int64)

    for lay in range(nranks):
        if not kernel.fits(state0[kernel.TOTAL], lay, rules):
            continue
        for spare in range(nranks):
            mine[0] = lay
            mine[1] = spare
            for d in range(small):
                _plant(mover, mine, 2, ranks1[d], 1, series0, state0, rules,
                       hands, series, state)
                tail._paid_both(block, kernel.lay(hands, series, state, kernel.slot_of_rank(
                    hands[mover], lay, suits), rules, block), paid)
                under[lay, spare, d] = tail.exact_pair(
                    hands, series, state, rules, utility, base0 + paid[0], base1 + paid[1],
                    need0, need1, pair, sh, ss, sst, acts, tblock, gained, banked, best, mark)

    stranded = False
    for p in range(ranks2.shape[0]):
        first, second = ranks2[p, 0], ranks2[p, 1]
        chosen, mark_at, flag = 0, 0.0, False
        for slot in range(2):
            lay = first if slot == 0 else second
            spare = second if slot == 0 else first
            if slot == 1 and first == second:
                continue
            if not kernel.fits(state0[kernel.TOTAL], lay, rules):
                continue
            total, mass = 0.0, 0.0
            for d in range(small):
                total += w_one[d] * under[lay, spare, d]
                mass += w_one[d]
            if mass > 0.0:
                total /= mass
            if not flag or (total > mark_at if bigger else total < mark_at):
                mark_at, chosen, flag = total, slot, True
        ok[p] = flag
        if not flag:
            stranded = True
            continue
        lay = first if chosen == 0 else second
        spare = second if chosen == 0 else first
        for d in range(small):
            out[p, d] = under[lay, spare, d]

    if not stranded:
        return

    leader = 1 - state0[kernel.LAST] if state0[kernel.LAST] != tariff.NOBODY else mover
    went0, went1 = 0, 0
    if state0[kernel.LAST] == 0:
        went0 = tariff.PER_GO
    elif state0[kernel.LAST] == 1:
        went1 = tariff.PER_GO
    if leader == mover:
        #: `under` is finished with, and the recursion cannot reach this branch again: at a count
        #: of nothing every holding has a legal card and no mover is stranded
        fresh = np.zeros(series0.shape[0], dtype=np.int64)
        blank = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
        blank[kernel.TURN] = mover
        blank[kernel.LAST] = tariff.NOBODY
        spare_ok = np.zeros(ranks2.shape[0], dtype=np.bool_)
        _rows21(ranks1, ranks2, fresh, blank, rules, utility, base0 + went0, base1 + went1,
                need0, need1,
                w_one, alt, spare_ok, under, alt, pair, hands, series, state, block,
                sh, ss, sst, acts, tblock, gained, banked, best, mark)

    for p in range(ranks2.shape[0]):
        if ok[p]:
            continue
        mine[0] = ranks2[p, 0]
        mine[1] = ranks2[p, 1]
        for d in range(small):
            answers = kernel.fits(state0[kernel.TOTAL], ranks1[d, 0], rules)
            if answers or leader != mover:
                out[p, d] = _held_line(mover, mine, 2, ranks1[d], 1, series0, state0, rules,
                                       utility, base0, base1, need0, need1, pair, hands, series, state,
                                       sh, ss, sst, acts, tblock, gained, banked, best, mark)
            else:
                out[p, d] = alt[p, d]


@njit(cache=True)
def _rows12(ranks1, ranks2, series0, state0, rules, utility, base0, base1, need0, need1,
            w_one, out, ok,
            under, alt, spare_ok, pair, hands, series, state, block,
            sh, ss, sst, acts, tblock, gained, banked, best, mark):
    """
    A ply-5 leaf whose mover holds **one** card against two. `out[mover class][opponent class]`.

    One card is no choice, and once it is laid the mover is spent and the opponent holds everything
    still in play. The only decision appears when the mover *cannot* lay: it passes, and the
    opponent then chooses two-against-one-hidden, which is `_rows21` with the seats swapped.
    """
    mover = state0[kernel.TURN]
    small = ranks1.shape[0]
    mine = np.empty(1, dtype=np.int64)

    stranded = False
    for p in range(small):
        lay = ranks1[p, 0]
        ok[p] = kernel.fits(state0[kernel.TOTAL], lay, rules)
        if not ok[p]:
            stranded = True
            continue
        mine[0] = lay
        for d in range(ranks2.shape[0]):
            out[p, d] = _held_line(mover, mine, 1, ranks2[d], 2, series0, state0, rules,
                                   utility, base0, base1, need0, need1, pair, hands, series, state,
                                   sh, ss, sst, acts, tblock, gained, banked, best, mark)
    if not stranded:
        return

    held = np.empty(kernel.STATE_SLOTS, dtype=np.int64)
    for i in range(kernel.STATE_SLOTS):
        held[i] = state0[i]
    held[kernel.TURN] = 1 - mover
    _rows21(ranks1, ranks2, series0, held, rules, utility, base0, base1, need0, need1,
            w_one, alt, spare_ok,
            under, alt, pair, hands, series, state, block,
            sh, ss, sst, acts, tblock, gained, banked, best, mark)

    leader = 1 - state0[kernel.LAST] if state0[kernel.LAST] != tariff.NOBODY else mover
    for p in range(small):
        if ok[p]:
            continue
        mine[0] = ranks1[p, 0]
        for d in range(ranks2.shape[0]):
            answers = False
            for slot in range(2):
                if kernel.fits(state0[kernel.TOTAL], ranks2[d, slot], rules):
                    answers = True
            if answers or leader != mover:
                out[p, d] = alt[d, p]
            else:
                out[p, d] = _held_line(mover, mine, 1, ranks2[d], 2, series0, state0, rules,
                                       utility, base0, base1, need0, need1, pair, hands, series, state,
                                       sh, ss, sst, acts, tblock, gained, banked, best, mark)


@njit(cache=True)
def _rows30(ranks3, series0, state0, rules, utility, base0, base1, need0, need1,
            out, board, pair,
            hands, series, state, sh, ss, sst, acts, tblock, gained, banked, best, mark):
    """
    A ply-5 leaf whose mover holds **three** against none. Nothing is hidden from anybody.

    `board` is where the chosen line leaves the score, which §4.3j reads: the mover still
    chooses on `utility`, and this is written off the line that choice picked.
    """
    mover = state0[kernel.TURN]
    empty = np.empty(1, dtype=np.int64)
    for p in range(ranks3.shape[0]):
        out[p, 0] = _held_line(mover, ranks3[p], 3, empty, 0, series0, state0, rules,
                               utility, base0, base1, need0, need1, pair, hands, series, state,
                               sh, ss, sst, acts, tblock, gained, banked, best, mark)
        board[p, 0] = (base0 + pair[0]) * packing.BOARD + (base1 + pair[1])


def scratch_walk(size):
    """Scratch the forced walk reuses across every cell of a tabulate."""
    return (np.zeros((2, size.kept), dtype=np.int64),
            np.zeros(2 * size.kept, dtype=np.int64),
            np.zeros(kernel.STATE_SLOTS, dtype=np.int64),
            np.zeros((tariff.MAX_AWARDS, 3), dtype=np.int64),
            np.zeros(size.ranks, dtype=np.int64),
            np.zeros(1, dtype=np.int64))


@njit(cache=True)
def _forced(mover, first, second, theirs, series0, state0, rules,
            hands, series, state, block, acts, out):
    """
    The tail's awards in order when the mover plays `first` then `second`, packed into one key.

    **No objective and no belief reach this.** The mover holds two cards and the opponent one, so
    the mover's whole strategy is the order it intends; pin that and nobody chooses again, and
    what the line pays becomes arithmetic. That is what lets a tabulate be shared across boards
    and across iterations (§4.3c).

    The order is an *intention*, not a script: a seat that must act and cannot play its intended
    card plays the other, because the rules give it no choice. So every `(first, second)` names a
    line, including the ones where the mover is stuck and the go reorders it.

    `out[0]` carries how many awards the line earned, which is what a caller checks `line.MOST_AWARDS`
    against: past the cap the extras are dropped, and two different lines would pack the same.
    """
    mine = np.empty(2, dtype=np.int64)
    mine[0] = first
    mine[1] = second
    _plant(mover, mine, 2, theirs, 1, series0, state0, rules, hands, series, state)
    suits = rules[tariff.SUITS]
    key, at, mine_laid = np.int64(0), 0, 0
    while True:
        key, at = packing.record(block, kernel.settle(hands, state, rules, block), key, at)
        if kernel.spent(hands):
            break
        seat = state[kernel.TURN]
        slot = -1
        if seat == mover and mine_laid == 0 and kernel.fits(state[kernel.TOTAL], first, rules):
            slot = kernel.slot_of_rank(hands[seat], first, suits)
        if slot < 0:
            #: `settle` leaves a seat that can act, so this always finds one
            kernel.playable_ranks(hands[seat], state[kernel.TOTAL], rules, acts)
            slot = kernel.slot_of_rank(hands[seat], acts[0], suits)
        if seat == mover:
            mine_laid += 1
        key, at = packing.record(block, kernel.lay(hands, series, state, slot, rules, block), key, at)
    out[0] = at
    return key


@njit(cache=True)
def sweep_lines(all_series, all_state, ranks1, rules, slots, worst,
                hands, series, state, block, acts, got):
    """
    Every unit by every cell of its tensor, marking the distinct lines and the longest seen.

    **Every cell, not the dealable ones.** The tabulate writes an index for a cell whether or not
    the deck could deal it -- a fifth of a percent to a twentieth of the units are public lines
    it cannot -- and an index with no entry behind it would read off the end of the resolve's
    row. Which cells get read is §4.4a's business and not this table's.
    """
    nranks = rules[tariff.RANKS]
    small = ranks1.shape[0]
    for u in range(all_series.shape[0]):
        mover = all_state[u, kernel.TURN]
        for first in range(nranks):
            for second in range(nranks):
                for d in range(small):
                    key = _forced(mover, first, second, ranks1[d], all_series[u],
                                  all_state[u], rules, hands, series, state, block, acts, got)
                    if got[0] > worst[0]:
                        worst[0] = got[0]
                    packing.stash(key, slots)


@njit(cache=True)
def tabulate_lines(ranks1, series0, state0, rules, lines, out,
                   hands, series, state, block, acts, got):
    """
    One unit's tensor as indices into the shared line table, in place of summed score pairs.

    Objective-free, belief-free and `paid`-free exactly as the pair was (§4.3c) -- an order is no
    more board-dependent than a sum -- and it is the same two bytes a cell, because an index into
    a few thousand lines is as wide as the pair it replaces.
    """
    nranks = rules[tariff.RANKS]
    mover = state0[kernel.TURN]
    small = ranks1.shape[0]
    for first in range(nranks):
        for second in range(nranks):
            for d in range(small):
                key = _forced(mover, first, second, ranks1[d], series0, state0, rules,
                              hands, series, state, block, acts, got)
                out[first, second, d] = packing.find_line(key, lines)


@njit(cache=True)
def tabulate_alt_lines(ranks1, width, rules, lines, alt,
                       hands, series, state, block, acts, got):
    """`tabulate_alt`'s reset tensors, as line indices."""
    nranks = rules[tariff.RANKS]
    small = ranks1.shape[0]
    fresh = np.zeros(width, dtype=np.int64)
    for mover in range(2):
        blank = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
        blank[kernel.TURN] = mover
        blank[kernel.LAST] = tariff.NOBODY
        for first in range(nranks):
            for second in range(nranks):
                for d in range(small):
                    key = _forced(mover, first, second, ranks1[d], fresh, blank, rules,
                                  hands, series, state, block, acts, got)
                    alt[mover, first, second, d] = packing.find_line(key, lines)


@njit(cache=True)
def _fill_lines(utility, paids, lines, need0, need1, high, rows, seen, out):
    """`resolved_lines`' loop, which is 122 bases by a few thousand lines."""
    got = np.empty(2, dtype=np.int64)
    for slot in range(paids.shape[0]):
        for at in range(lines.shape[0]):
            packing.walked(lines[at], paids[slot, 0], paids[slot, 1], need0, need1,
                           rows, seen, got)
            out[slot, at] = utility[min(got[0], high), min(got[1], high)]


@njit(cache=True)
def _fill_boards(paids, lines, need0, need1, rows, seen, out):
    """`boarded_lines`' loop. Packs the pair as `pone * line.BOARD + dealer`."""
    got = np.empty(2, dtype=np.int64)
    for slot in range(paids.shape[0]):
        for at in range(lines.shape[0]):
            packing.walked(lines[at], paids[slot, 0], paids[slot, 1], need0, need1,
                           rows, seen, got)
            out[slot, at] = got[0] * packing.BOARD + got[1]


def boarded_lines(paids, lines, needs) -> np.ndarray:
    """
    Where each line leaves the board, packed, keyed `[base slot][line index]`.

    **The same shape `resolved_lines` has, and that is the point.** It is passed to a resolve as
    its `report` (§4.3a): the mover still chooses on the objective, and what is read off the line
    it chose is the board it ends on rather than what that board is worth. A caller wanting the
    distribution of outcomes rather than their mean reads this, and reads it off the game that
    was actually played rather than off a game played to maximise a board.

    Packed because a resolve's arrays carry one number a cell. `float64` holds a board exactly:
    the widest pack is well inside 2^53.
    """
    paids = np.ascontiguousarray(paids, dtype=np.int64)
    out = np.empty((paids.shape[0], lines.shape[0]), dtype=np.float64)
    _fill_boards(paids, np.ascontiguousarray(lines, dtype=np.int64),
                 int(needs[0]), int(needs[1]), *packing.walk_room(), out)
    return out


def resolved_lines(utility, paids, lines, needs) -> np.ndarray:
    """
    `utility` re-keyed as `[base slot][line index]`, each line walked from its board.

    **This is the half a score pair could not do.** A hand stops the moment somebody reaches the
    target, so what a tail pays depends on the board it is played from -- and a tabulate that
    knows no board cannot say where to stop. An order can be stopped here, which is the whole
    reason the tensor holds one.

    `needs` is what each seat still needs, in the same window-relative points `utility` is
    indexed by: the board is a shift of that table's indices (§4.3b builds no board into the
    window), and the two seats are shifted by different amounts, so one threshold would be
    right for at most one of them. It belongs with the objective, and travels with it.

    **The shape is what makes it quick.** Reading the objective at `utility[base + got]` costs
    two loads and two adds a cell, and the adds cannot be hoisted because they depend on the
    cell. Re-keyed, the base is fixed for a whole unit and the inner access is one load into a
    row that stays in cache -- measured at **1.64x** on the resolve's hot loop. Rows are built
    only for the bases the window visits, because a row per base over a dense range would cost
    more than the re-keying saves.
    """
    paids = np.ascontiguousarray(paids, dtype=np.int64)
    want = int(paids.max()) + packing.MOST
    if want > utility.shape[0] - 1:
        raise ValueError(f'a {utility.shape[0]}-wide objective cannot hold a board of '
                         f'{want - packing.MOST} plus a tail of {packing.MOST}; it needs {want + 1}')
    out = np.empty((paids.shape[0], lines.shape[0]), dtype=np.float64)
    _fill_lines(np.ascontiguousarray(utility, dtype=np.float64), paids,
                np.ascontiguousarray(lines, dtype=np.int64), int(needs[0]), int(needs[1]),
                utility.shape[0] - 1, *packing.walk_room(), out)
    return out


@njit(cache=True)
def resolve_21(pairs, alts, ranks1, ranks2, state0, rules, utility, report, slot0, slot1,
               w_one, out, scores, kw, k0):
    """
    A tabulated unit read against one objective and one belief. `out[mover class][opponent class]`.

    **Two tables: one the mover decides by, one this reports.** `utility` governs every argmax
    below and `report` is what lands in `out`; passing the same array for both is the ordinary
    solve. They separate because a caller may need a *different functional of the same play* --
    the probability of one outcome, say -- without disturbing the strategy that produced it. An
    indicator passed as `utility` would make the mover play to maximise that one outcome, which
    is a different game; passed as `report` it measures the game actually being played.

    That is §4.3a stated more exactly than the single-table form could: the objective governs the
    *choice*, and what is read off afterwards is free.

    **Three argmaxes, because the mover knows different things in each.** Where it can lay now it
    chooses on the belief, guessing at the one card the opponent holds. Where it is stuck and the
    opponent answers, that card is on the table before the mover picks an order, so the choice is
    per cell with nothing hidden. Where neither can act, the go opens a fresh series the mover
    leads still guessing, which is `alt`.

    This is the per-iteration half of §4.3b's split: no walk runs here, and the objective is
    applied to each outcome before the average the argmax reads, which is what §4.3a requires.

    `slot0` and `slot1` are rows of `resolved_lines`: the base the leaf carries, and the base
    after the go the public record already shows. Which row the go line reads is the caller's to
    say, because the caller is what built the rows.

    **The belief is the mover's own where `k0` says so** (`model/removal.py`). `w_one` is the
    one-card seat's reach, one vector for every class the mover might hold; a mover holding a
    card of a rank makes that rank less likely opposite, so the choice for class `p` reads
    `w_one[d] * kw[k0 + p * len(w_one) + d]`. `k0 < 0` is the two-deck belief, unweighted.
    """
    mover = state0[kernel.TURN]
    bigger = mover == 0
    small = ranks1.shape[0]
    here = state0[kernel.TOTAL]
    last = state0[kernel.LAST]
    leader = 1 - last if last != tariff.NOBODY else mover
    alt = alts[mover]

    for p in range(ranks2.shape[0]):
        a = ranks2[p, 0]
        b = ranks2[p, 1]
        free = kernel.fits(here, a, rules) or kernel.fits(here, b, rules)

        #: both orders priced per opponent card, kept so the chosen one is not priced twice
        chosen, mark, flag = 0, 0.0, False
        for slot in range(2):
            first = a if slot == 0 else b
            second = b if slot == 0 else a
            if slot == 1 and a == b:
                for d in range(small):
                    scores[1, d] = scores[0, d]
                continue
            if free and not kernel.fits(here, first, rules):
                for d in range(small):
                    scores[slot, d] = 0.0
                continue
            total, mass = 0.0, 0.0
            for d in range(small):
                if free:
                    score = utility[slot0, pairs[first, second, d]]
                else:
                    score = utility[slot1, alt[first, second, d]]
                scores[slot, d] = score
                w = w_one[d] if k0 < 0 else w_one[d] * kw[k0 + p * small + d]
                total += w * score
                mass += w
            if mass > 0.0:
                total /= mass
            if not flag or (total > mark if bigger else total < mark):
                mark, chosen, flag = total, slot, True

        pick = a if chosen == 0 else b
        rest = b if chosen == 0 else a
        if free:
            #: the choice was made on `utility`; what is written is `report` of the same line
            for d in range(small):
                out[p, d] = report[slot0, pairs[pick, rest, d]]
            continue

        for d in range(small):
            if kernel.fits(here, ranks1[d, 0], rules) or leader != mover:
                best, show, seen = 0.0, 0.0, False
                for slot in range(2):
                    first = a if slot == 0 else b
                    second = b if slot == 0 else a
                    if slot == 1 and a == b:
                        continue
                    score = utility[slot0, pairs[first, second, d]]
                    if not seen or (score > best if bigger else score < best):
                        best, seen = score, True
                        show = report[slot0, pairs[first, second, d]]
                out[p, d] = show
            else:
                out[p, d] = report[slot1, alt[pick, rest, d]]


@njit(cache=True)
def tabulate_12(ranks1, ranks2, series0, state0, rules, utility, base0, base1, need0, need1,
                base, board, usealt,
                pair, hands, series, state, sh, ss, sst, acts, tblock, gained, banked, best, mark):
    """
    The belief-free half of a leaf whose mover holds **one** card, and where the other half is.

    One card is no choice, so every row the mover can lay is a forced line against a holding the
    opponent is not hiding from anybody at that point -- perfect information, and nothing a belief
    could move. The rows the mover cannot lay are the exception: it passes, and the opponent then
    chooses two-against-one-hidden. `usealt` marks those cells, and `resolve_12` fills them.

    `base` is in utility and so is rebuilt per board; it is the small half.
    """
    mover = state0[kernel.TURN]
    small = ranks1.shape[0]
    here = state0[kernel.TOTAL]
    last = state0[kernel.LAST]
    leader = 1 - last if last != tariff.NOBODY else mover
    mine = np.empty(1, dtype=np.int64)
    for p in range(small):
        lay = ranks1[p, 0]
        free = kernel.fits(here, lay, rules)
        mine[0] = lay
        for d in range(ranks2.shape[0]):
            answers = False
            for slot in range(2):
                if kernel.fits(here, ranks2[d, slot], rules):
                    answers = True
            if not free and (answers or leader != mover):
                usealt[p, d] = True
                base[p, d] = 0.0
                board[p, d] = 0.0
                continue
            usealt[p, d] = False
            base[p, d] = _held_line(mover, mine, 1, ranks2[d], 2, series0, state0, rules,
                                    utility, base0, base1, need0, need1, pair, hands, series,
                                    state, sh, ss, sst, acts, tblock, gained, banked, best,
                                    mark)
            board[p, d] = (base0 + pair[0]) * packing.BOARD + (base1 + pair[1])


@njit(cache=True)
def resolve_12(base, shown, usealt, pairs, alts, ranks1, ranks2, swapped, rules,
               utility, report, slot0, slot1, w_one, out, work, scores, kw, k0):
    """
    A tabulated one-against-two leaf read against one belief.

    Everything the mover can answer came out of `tabulate_12` and is already utility. What is left
    is the pass, and a pass hands the choice to the opponent -- which is `resolve_21` with the
    seats swapped, so the two shapes share one tensor and one resolve.
    """
    resolve_21(pairs, alts, ranks1, ranks2, swapped, rules, utility, report,
               slot0, slot1, w_one, work, scores, kw, k0)
    for p in range(out.shape[0]):
        for d in range(out.shape[1]):
            out[p, d] = work[d, p] if usealt[p, d] else shown[p, d]


@njit(cache=True)
def scale_into(leafv, weight, scale):
    """`leafv *= weight * scale`, in one pass over the largest array in the solve."""
    for i in range(weight.shape[0]):
        leafv[i] *= weight[i] * scale


@njit(cache=True)
def resolve_sweep(first, stop, holds, unit, turn, told, series_all, state_all, slot_all,
                  rows_at, rows_n, rows_i, cols_at, cols_n, cols_i,
                  bel_at, bel_n, bel_i, bel_off, reach, base_at,
                  store21, swap21, base12, show12, flag12, store30, show30, alts,
                  ranks1, ranks2, rules, utility, report, leafv,
                  out21, out12, work, scores, w_one, series, state, kw, k_at, weight, scale):
    """
    Every leaf resolved and scattered into the flat leaf array, in one call. Where `weight` is not
    empty each value is written times `weight * scale` (the one-deck weight), which is the product
    `scale_into` took in a second pass, in the same order.

    **The loop is the optimization, not the arithmetic inside it.** Measured leaf by leaf from
    Python the resolve costs 51 us, of which 3.6 us is this kernel and the rest is the interpreter
    building index arrays for the compaction -- the same gap §4.1c found in the CFR pass, for the
    same reason. Compiled, the scatter is a pair of nested loops over indices that are already
    arrays.

    Reads the belief straight out of the solve's `reach`, expanded into the ladder's class space
    and compacted again on the way out, because the kernels index every class and the solver
    indexes only what §4.4a leaves admissible.
    """
    small = w_one.shape[0]
    scaled = weight.shape[0] > 0
    for leaf in range(first, stop):
        for i in range(series.shape[0]):
            series[i] = series_all[leaf, i]
        for i in range(state.shape[0]):
            state[i] = state_all[leaf, i]
        slot0 = slot_all[leaf, 0]
        slot1 = slot_all[leaf, 1]
        mine = holds[leaf]

        if mine != 3:
            for k in range(small):
                w_one[k] = 0.0
            seat = told[leaf]
            start = bel_at[leaf]
            for j in range(bel_n[leaf]):
                w_one[bel_i[start + j]] = reach[seat, bel_off[leaf] + j]

        if mine == 2:
            resolve_21(store21[unit[leaf]], alts, ranks1, ranks2, state, rules, utility,
                       report, slot0, slot1, w_one, out21, scores, kw, k_at[leaf])
        elif mine == 1:
            at = unit[leaf]
            state[kernel.TURN] = 1 - state[kernel.TURN]
            resolve_12(base12[at], show12[at], flag12[at], swap21[at], alts, ranks1, ranks2,
                       state, rules, utility, report, slot0, slot1, w_one, out12, work,
                       scores, kw, k_at[leaf])

        wide = cols_n[leaf]
        out = base_at[leaf]
        here = turn[leaf]
        for r in range(rows_n[leaf]):
            pr = rows_i[rows_at[leaf] + r]
            for c in range(wide):
                cc = cols_i[cols_at[leaf] + c]
                if mine == 3:
                    got = show30[unit[leaf], pr if here == 0 else cc, 0]
                elif mine == 2:
                    got = out21[pr, cc] if here == 0 else out21[cc, pr]
                else:
                    got = out12[pr, cc] if here == 0 else out12[cc, pr]
                at = out + r * wide + c
                leafv[at] = got * (weight[at] * scale) if scaled else got


@njit(cache=True, parallel=True)
def resolve_sweep_parallel(chunks, stop, holds, unit, turn, told, series_all, state_all, slot_all,
                           rows_at, rows_n, rows_i, cols_at, cols_n, cols_i,
                           bel_at, bel_n, bel_i, bel_off, reach, base_at,
                           store21, swap21, base12, show12, flag12, store30, show30, alts,
                           ranks1, ranks2, rules, utility, report, leafv,
                           out21, out12, work, scores, w_one, series, state, kw, k_at, weight,
                           scale):
    """
    `resolve_sweep` over `[0, stop)` split into `chunks` runs across threads, **bit for bit the
    same**: a leaf reads the belief and the tables and writes only its own slice of `leafv`, so the
    leaves are independent once each run has its own copy of the scratch -- `out21` to `state`, the
    only arrays the kernels write. More chunks than threads, since leaves differ in cost.
    """
    for t in prange(chunks):
        lo = (stop * t) // chunks
        hi = (stop * (t + 1)) // chunks
        resolve_sweep(lo, hi, holds, unit, turn, told, series_all, state_all, slot_all,
                      rows_at, rows_n, rows_i, cols_at, cols_n, cols_i,
                      bel_at, bel_n, bel_i, bel_off, reach, base_at,
                      store21, swap21, base12, show12, flag12, store30, show30, alts,
                      ranks1, ranks2, rules, utility, report, leafv,
                      out21.copy(), out12.copy(), work.copy(), scores.copy(), w_one.copy(),
                      series.copy(), state.copy(), kw, k_at, weight, scale)


@njit(cache=True)
def five_matrix(mover_holds, ranks1, ranks2, ranks3, series0, state0, rules, utility,
                base0, base1, need0, need1, w_one, out, board,
                hands, series, state, block, under, alt, ok_one, ok_two, ok_three, pair,
                sh, ss, sst, acts, tblock, gained, banked, best, mark):
    """
    One ply-5 leaf's matrix, as `out[mover class][opponent class]`, in **utility**.

    `utility[pone points, dealer points]` is the objective, and `base0`/`base1` are what the public
    record has already paid on the way to this leaf (§4.3a). An affine table recovers the point
    differential and with it the EV solve; any other table is read the same way, which is §4.3's
    requirement that no component refuse a non-affine objective.

    **The objective reaches inside rather than being applied afterwards**, because the mover's lay
    is chosen here: a kernel maximising points optimises the wrong thing the moment `W` is not
    affine, and no amount of converting the answer repairs it.

    `mover_holds` is 1, 2 or 3. **The belief is always over a single card** whichever shape it is:
    three cards remain, so whoever chooses is guessing at one opponent card, never at a holding.
    """
    if mover_holds == 2:
        _rows21(ranks1, ranks2, series0, state0, rules, utility, base0, base1, need0, need1,
                w_one, out,
                ok_two, under, alt, pair, hands, series, state, block,
                sh, ss, sst, acts, tblock, gained, banked, best, mark)
    elif mover_holds == 1:
        _rows12(ranks1, ranks2, series0, state0, rules, utility, base0, base1, need0, need1,
                w_one, out,
                ok_one, under, alt, ok_two, pair, hands, series, state, block,
                sh, ss, sst, acts, tblock, gained, banked, best, mark)
    else:
        _rows30(ranks3, series0, state0, rules, utility, base0, base1, need0, need1,
                out, board, pair,
                hands, series, state, sh, ss, sst, acts, tblock, gained, banked, best, mark)
