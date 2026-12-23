"""
version_5's champion, playing on version_6's ladder (DESIGN.md §4.6, M14 step 7).

§2.3 is the result this project is designed around: an exactly evaluated tail lost 5.4 rating
points to a sampled one, because exactness against a uniform prior lost to noise against a
reach-weighted one. §4.1 and §4.2 are the two consequences, and nothing version_6 has measured so
far says what they are **worth**. The only measurement that does is version_5's champion against
version_6's, on one ladder, under one set of rules.

**Only the policy crosses.** version_6 deals, plays and scores; the other version's bot answers
"which card" and nothing else. So no second implementation of a rule is in play and the two
cannot disagree about what a hand is worth -- which is what makes this a state adapter and a
wrapper rather than a protocol.

**It lives outside `src/` and that is the point.** `tools/` is already outside the tree for an
argument of exactly this shape -- a linter that checks the layers must not be one of them -- and a
harness measuring two versions against each other is not a component of either. No file under
`version_6/src/` imports version_5, so §4.5's table is untouched and the dependency cannot outlive
the measurement. The convention that two versions' bots are incompatible stands; this is one
harness that crosses the line on purpose.

**What version_6 had to provide is that the ladder rates anything answering the protocol** --
a `name`, `reseed` and `choose` -- rather than a subclass of `bot/serving.Bot`. That is M13's "it
rates whatever it is given", taken literally.

Three things the translation has to get right, each of which fails silently:

  * **version_5's `PlayerState` rejects a numpy integer.** Its `__post_init__` type-checks, so
    everything crossing is coerced with `int()`. A `np.int64` plays and scores correctly for a
    long way before anything notices.
  * **`gone` is not the same field in the two versions.** version_5's is the cards laid in
    *earlier* series; version_6's is every card laid this hand. The current series is the last
    `len(laid)` of version_6's, so the split is positional and exact rather than inferred.
  * **`played` has no version_6 field and is not empty.** It is every card laid this hand in
    order, which is version_6's `gone` entire. Left empty it would not raise -- a solved head keys
    on `public`, and the ranks are there -- so what would break is the show, and only for a
    policy that resumes a hand.
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_5.src.ladder import field as v5field  # noqa: E402
from version_5.src.ladder import rung as v5rung  # noqa: E402
from version_5.src.rules.seats import Seat as V5Seat  # noqa: E402
from version_5.src.rules.size import Size as V5Size  # noqa: E402
from version_5.src.state.player import PlayerState as V5State  # noqa: E402
from version_6.src.rules.seats import slot_of  # noqa: E402
from version_6.src.rules.size import Size  # noqa: E402

#: version_5's seats by slot, which is the one thing the two enumerations agree on: version_6's
#: `Seat` carries an integer slot and version_5's carries a string, so neither converts to the
#: other and the slot is what both are indexed by
V5_SEATS = (V5Seat.PONE, V5Seat.DEALER)

#: every field of a `Size`, which the two versions happen to share exactly. Listed rather than
#: mapping the five named sizes, so that a reduced size version_5 never named still crosses --
#: and so that a field added to either one fails here rather than silently defaulting
FIELDS = ('ranks', 'suits', 'dealt', 'kept', 'target', 'fifteen', 'limit', 'court', 'jack')

#: the rung §2.3 is about: version_5's best discard crossed with its solved head, served at the
#: board it was solved at. `field.EV_BOARD` is `(0, 0)` and the model is board-free, so one solve
#: serves every board -- which is why this is a rung and not a band
CHAMPION = 'd-ev+p-head'


def sized(size: Size) -> V5Size:
    """The same deck, as version_5 spells it."""
    return V5Size(**{name: getattr(size, name) for name in FIELDS})


def crossed(state, size: V5Size) -> V5State:
    """
    One seat's view, as version_5's `PlayerState`.

    **Everything is coerced to `int` on the way through.** version_5 type-checks in
    `__post_init__` and version_6 answers in numpy integers wherever an array was involved, so
    the coercion is the adapter's and not a caller's to remember.

    `gone` and `played` are the two fields that are not a rename. version_6 keeps one list of
    every card laid this hand; version_5 keeps the earlier series in `gone` and the whole hand in
    `played`, and the current series is the tail of the list `laid` counts the ranks of.
    """
    whole = tuple(int(card) for card in state.gone)
    #: the current series is the last `len(laid)` cards laid, so what version_5 calls `gone` is
    #: everything before it. Positional because both lists are in lay order
    earlier = whole[:len(whole) - len(state.laid)]
    return V5State(
        seat=V5_SEATS[slot_of(state.seat)],
        held=tuple(int(card) for card in state.held),
        thrown=tuple(int(card) for card in state.thrown),
        starter=None if state.starter is None else int(state.starter),
        laid=tuple(int(rank) for rank in state.laid),
        gone=earlier,
        total=int(state.total),
        opponent_cards=int(state.opponent_cards),
        scores=tuple(int(one) for one in state.scores),
        size=size,
        public=tuple((int(slot), int(rank), int(onto)) for slot, rank, onto in state.public),
        played=whole)


class Champion:
    """
    One version_5 player, answering version_6's bot protocol.

    **`choose` dispatches on the starter, which is version_6's rule and not version_5's.**
    version_6's driver asks one question -- what do you do here -- and a player tells a discard
    from a lay by whether the starter has been cut. version_5 asks two, `discard` and `choose`.
    So the dispatch lives here, which is the whole difference between the two protocols.

    **The name is version_5's rung name** and is not decorated with the version. A rating table is
    keyed by name, and `d-ev+p-head` already means one policy forever (version_5 §9.1); calling it
    something else here would make this run's numbers incomparable with version_5's own.
    """

    __slots__ = ('name', 'size', 'who')

    def __init__(self, who, size: V5Size, name: str = CHAMPION):
        self.name = name
        self.size = size
        self.who = who

    def reseed(self, value: int) -> None:
        """version_5 returns the player from `reseed` and version_6 returns nothing."""
        self.who.reseed(int(value))

    def choose(self, state):
        """A throw before the starter is cut and a card after it, which is version_6's protocol."""
        got = crossed(state, self.size)
        if state.starter is None:
            return tuple(int(card) for card in self.who.discard(got))
        return int(self.who.choose(got))

    def __repr__(self) -> str:
        return f'<Champion {self.name!r} from version_5>'


def built(size: Size, seed: int = 0, root=None, name: str = CHAMPION) -> Champion:
    """
    version_5's champion, from the artifacts it left on disk.

    **Built rather than solved.** version_5's head is fourteen minutes at `STANDARD` and its swept
    throw table is a sweep of 962,988 classes; both are on disk under `version_5/resources`, and
    `served=True` is what reads the table instead of ranking fifteen splits a discard. The whole
    build is about thirteen seconds, which is why the adapter can be a function rather than a
    cached artifact of version_6's own.

    A rung version_5 cannot build at this size raises here rather than returning something weaker
    under the champion's name, which would be the one failure a rating cannot survive.
    """
    got = sized(size)
    parts = v5field.Parts(got, root)
    if parts.ev is None:
        raise ValueError(f'version_5 has no solved head for a {size.deck}-card deck: its champion '
                         'is an artifact and not something this rebuilds')
    throws, plays = v5field.discards(parts, served=True, root=root), v5field.plays(parts, root=root)
    first, second = name.split('+')
    if first not in throws or second not in plays:
        raise ValueError(f'{name!r} is not a crossing of version_5 '
                         f'{sorted(throws)} with {sorted(plays)}')
    rung = v5rung.Crossed(got, throws[first], plays[second], name=name)
    return Champion(rung.player(seed=seed), got, name)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--rung', default=CHAMPION, help="version_5's rung, as `discard+play`")
    ask.add_argument('--seed', type=int, default=0)
    got = ask.parse_args()

    from version_6.src.rules.size import STANDARD
    began = time.perf_counter()
    who = built(STANDARD, seed=got.seed, name=got.rung)
    print(f'{who!r} built in {time.perf_counter() - began:.1f}s', flush=True)


if __name__ == '__main__':
    main()
