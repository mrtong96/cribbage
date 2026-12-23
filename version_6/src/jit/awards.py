"""
The scoring tariffs, the reasons and the rules row (DESIGN.md §3.2, §3.3, §5.3).

One place for the facts the play and the show both state. A fifteen is worth two *whenever* it
happens and a run needs three cards *wherever* it is counted: one tariff applied at two phases, not
two rules that agree. What differs between the phases is the **counting**, and that stays apart --
the show counts a whole holding with multiplicity, the play counts the cards laid since the last
reset. Those are different rules with similar names and they are not merged.

**The reason codes and the reason names are one fact.** A kernel writes an integer and a failure
reads a string, so the integers index the tuple rather than being assigned beside it.
`PLAY_REASONS` is a prefix of `HAND_REASONS` by construction: the six the play can award are the
first six of the nine a hand can award, and writing the lists separately made that two facts.

**The tariffs are not size-dependent, deliberately.** `Size` parameterizes the dimensions of the
game -- ranks, suits, the target, the limit, the total that makes a fifteen -- so the same kernels
score a five-rank deck. A variant paying three for a fifteen is not expressible, and making it so is
a decision rather than an omission.
"""
import functools

import numpy as np

#: what each rule pays
PER_FIFTEEN = 2
PER_PAIR = 2
PER_LIMIT = 2
PER_GO = 1
PER_NOBS = 1
PER_HEELS = 2

#: a run is three cards or it is not a run
RUN_MINIMUM = 3

#: the reason a kernel writes, as an integer. `PLAY_REASONS[code]` names it
FIFTEEN_MADE, PAIR, RUN, LIMIT_MADE, GO, LAST_CARD = range(6)

#: what the play can award, indexed by the codes above
PLAY_REASONS = ('fifteen', 'pair', 'run', 'limit', 'go', 'last card')

#: the three §5.3 adds outside the play, continuing the same numbering
HEELS, SHOW, CRIB = len(PLAY_REASONS), len(PLAY_REASONS) + 1, len(PLAY_REASONS) + 2

#: what a whole hand can award: the play's six, then §5.3's remaining three
HAND_REASONS = PLAY_REASONS + ('heels', 'show', 'crib')

#: absent, in every sense a kernel needs one: no seat, no card, no jack
NOBODY = EMPTY = NO_JACK = -1

#: `rules` row slots. **One row and one numbering**, read by the play and the show, each taking the
#: slots it needs. version_5 had two rows whose shared names disagreed on which column they were --
#: `COURT` was 1 to the play and 2 to the show, `FIFTEEN` was 2 and 3 -- so a row built by one and
#: read by the other returns a legal number from the wrong column and nothing reports it.
SUITS, RANKS, COURT, BIGGEST, FIFTEEN, LIMIT, JACK, TARGET, RULE_SLOTS = range(9)

#: what an award row carries
SEAT, POINTS, REASON = range(3)

#: the most awards one lay can produce: a fifteen, a pair, a run, and the point that closes it
MAX_AWARDS = 4


@functools.lru_cache(maxsize=32)
def rules_of(size) -> np.ndarray:
    """
    The size-dependent row every kernel here reads, so one kernel scores any size.

    **`size` is untyped on purpose.** `jit/` imports nothing outside itself (§4.5), so a size
    arrives by duck typing -- this reads `size.suits`, `size.ranks` and the rest without importing
    `rules.Size`. Annotating it would make the bottom layer depend on a layer above it for a type
    hint, which is how that rule gets lost.

    **Cached, and safe to share because the row is read-only.** Every kernel takes it as an
    argument and none writes to it, so one row per size serves the whole process -- which matters
    because a solver builds a `Play` per evaluated position and was rebuilding this each time. The
    cache is what makes `size` need to be hashable as well as duck-typed; every `Size` is frozen.
    """
    out = np.zeros(RULE_SLOTS, dtype=np.int64)
    out[SUITS] = size.suits
    out[RANKS] = size.ranks
    out[COURT] = size.court
    out[BIGGEST] = size.biggest
    out[FIFTEEN] = size.fifteen
    out[LIMIT] = size.limit
    out[JACK] = NO_JACK if size.jack is None else size.jack
    out[TARGET] = size.target
    out.flags.writeable = False
    return out
