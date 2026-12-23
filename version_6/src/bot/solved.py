"""
The fitted model, served (DESIGN.md §4.6, M14).

Three decisions a hand, and the model answers them in two different currencies:

  * the **discard** is fifteen splits priced off the solved play, which is `discard.split_values`
    and is a value per action like any other rung's (§4.3k);
  * a **lay inside the window** is the head's own mixture, published as a `Mixture` because that
    is what the solve produced and no price of it survives the round trip (§4.6);
  * a **lay past the window** is the ply-6 model under this seat's belief, priced by
    `decision.action_values`, because the window ends at ply five and three of a hand's eight lays
    are past it (§4.1a).

**Priced per decision and not cached, which is a property of the belief rather than a shortcut.**
`decision.Policy` keys on the position and the belief's *name*, and a deck belief is named by the
pool it drew from -- so two deals share an entry only where they leave the same cards unseen.
Measured over eight pairs at `CRAMPED`: 0 hits in 144 decisions, and none on the mirror arm
either, because two bots drawing from one mixture diverge on the first lay they disagree about. A
cache that cannot hit is an unbounded dict, so the tail prices directly and `Policy` stays what it
is for -- a solver whose belief is stated over classes and whose name is therefore coarse.

**The two halves that are not the model's, and are named rather than hidden.** The belief past the
window is `belief.deck` -- uniform over what this seat cannot account for, narrowed by what a go
has proved -- because the reach the head carries inside the window has no continuation past it and
nothing stored reconstructs one. §2.3 is the measurement that says this is the term worth
suspecting: an exactly evaluated tail lost 5.4 rating points to a sampled one for no other reason
than the prior it was read against. A policy-informed tail belief is therefore the first variant
the ladder should rate, and the ladder is how it should be judged rather than by argument.

**Both readings, chosen by what the artifact carries.** A model solved under an objective prices
its splits with `discard.value_under` and reads its tail under the same table; one solved without
an objective uses `value_of` and the differential. The spread the first needs travels in the file
(`model/fitted.py`) and the second has none. There is one `throws` and one `lays` either way,
because the objective is an argument to the pricing and not a second path through it (§4.3).

**The table a served model reads is indexed by the absolute board, and only the solver's is not.**
`discard.value_under` walks from `state.scores` and `ply6.below_under` stops at the target, so
both index `W` at the scores themselves -- which means **one table serves every board**, and what
is per-board is the model rather than the objective. The window-relative table §4.3b describes is
the boundary's, and the two coincide only at nil-nil.
"""
from version_6.src.bot.serving import SHARP, Bot, Mixture, pone_side
from version_6.src.model import belief, decision, discard, fitted, ply6
from version_6.src.rules.seats import slot_of

#: how many cards may remain for the ply-6 model to answer. Past three the opponent has choices of
#: its own and `below` refuses, which is the window's business and not the tail's
TAIL = 3


class Solved(Bot):
    """One fitted model, playing: a priced discard and the head's own mixture inside the window."""

    __slots__ = ('got', 'head', 'room', 'tail')

    def __init__(self, got: fitted.Fitted, layout=None, name: str = None, seed: int = 0,
                 temperature: float = SHARP):
        """
        `layout` is shared rather than built where a caller fields two bots over one enumeration.

        **The name comes from the artifact** unless a caller overrides it, so a rung carries the
        name of the run that made it rather than the name of whoever loaded it (§9.7).
        """
        super().__init__(got.name if name is None else name, seed=seed, temperature=temperature)
        self.got = got
        self.head = fitted.Mounted(got, layout)
        self.room = discard.counting_room(got.size)
        #: **the tail reads the same objective the discard does**, or neither does. A board model
        #: whose three lays past the window were still ranked on points would play to a board it
        #: was not trying to reach, which is §4.3a's complaint one ply lower down
        self.tail = ply6.below if got.table is None else ply6.below_under(got.table)

    def throws(self, state) -> dict:
        """
        What each throw is worth, priced off the solved play against the opponent's own tables.

        **A hero prices its opponent**, so the tables read here are the other seat's: the pone
        reads the dealer's and the dealer reads the pone's, which is what §4.3k means by each seat
        having its own policy. Keyed by the throw alone because six cards and a throw fix the keep.
        """
        seat = slot_of(state.seat)
        got = discard.split_values(self.got.size, state.kept, seat, self.got.pairs, self.got.axes,
                                   room=self.room, tables=self.got.tables[1 - seat],
                                   spread=self.got.spread, table=self.got.table,
                                   board=tuple(state.scores))
        return {throw: pone_side(value, state.seat) for (_, throw), value in got.items()}

    def expected(self, cards, seat, throw) -> dict:
        """
        What this model expected one throw to pay, as the four terms it priced the throw from.

        **Not a serving method, and it takes cards rather than a state for that reason.** A
        measurement asks about a hand that has already been played, by which time the state the
        throw was chosen from is gone. It reads no more than `throws` does -- this seat's own six
        cards -- so what a served policy must never see, this still cannot see.

        The four keep §4.3's orientations: `pegging` is this seat's differential, each show is
        points to whoever counts them, and `crib` is unsigned because whose it is, is the seat's
        business. How they combine is `discard.value_of` and is not restated here;
        `tests/bot/test_solved.py` pins the combination against `throws` instead.

        **Heels is not among them and no fifth term stands in for it.** The model prices from the
        board the hand stands at *after* the cut (§4.3j), so the dealer's two for a jack is
        outside what it claims rather than something it got wrong, and `ladder/audit.py` carries
        it as a row of its own.
        """
        slot = slot_of(seat)
        got = discard.terms_for(self.got.size, tuple(cards), slot, self.got.pairs, self.got.axes,
                                room=self.room, tables=self.got.tables[1 - slot])
        want = tuple(sorted(int(one) for one in throw))
        for one in got:
            if tuple(sorted(int(card) for card in one.throw)) == want:
                return {'pegging': float(one.pegging), 'own_show': one.mean('own_show'),
                        'their_show': one.mean('their_show'), 'crib': one.mean('crib')}
        raise ValueError(f'{want} is not a throw from {tuple(cards)}: this model was never asked '
                         'to price it')

    def lays(self, state) -> dict:
        """
        The head's mixture where the window reaches, and the ply-6 model's prices where it does not.

        The fall-through is the window ending and nothing else. A holding the support never
        admitted would fall through here too, and past five plies that is the tail's case anyway;
        **inside the window it has no answer at all**, so it raises rather than inventing one,
        which is a claim the suite checks rather than a hope.
        """
        weights = self.head.weights(state)
        if weights:
            return Mixture(weights)
        left = len(state.held) + state.opponent_cards
        if left > TAIL:
            raise ValueError(f'{left} cards remain and the head has no mixture here: this seat is '
                             'inside the window and no model answers for it')
        return decision.action_values(state, self.tail,
                                      belief.deck(state, state.opponent_cards))


class Boarded(Bot):
    """
    One rung made of many models: board-aware where the loop has been, and the EV model elsewhere.

    **A board model answers for one board and a game moves between them** (§4.3r). The walk sweeps
    `s_h + s_v` downwards, so a hand only ever raises the total and every board a game reaches
    from here was trained before this one -- which is what makes a board-aware seat playable at
    all, and is the second thing that ordering buys after the DAG.

    **The fallback is the EV model and is named rather than silent.** A board the loop has not
    reached plays the policy the edge is measured against, so a gap in the field reads as "no gain
    claimed here" instead of as a crash, and `covers` is how a measurement states where the field
    was real.

    **It holds models and not paths**, as `Solved` does. A spread is 310 MiB at `STANDARD`
    (§4.3j), so residency over a long walk is a decision with a budget behind it and belongs to
    the caller that owns the run -- not to a bot deciding mid-hand that it is time to read a file.
    """

    __slots__ = ('held', 'blind')

    def __init__(self, held: dict, blind: Solved, name: str = None, seed: int = 0,
                 temperature: float = SHARP):
        super().__init__(blind.name if name is None else name, seed=seed,
                         temperature=temperature)
        self.held = {tuple(board): one for board, one in held.items()}
        self.blind = blind
        for board, one in self.held.items():
            if tuple(one.got.board) != board:
                raise ValueError(f'{one.name!r} was solved at {tuple(one.got.board)} and is '
                                 f'fielded at {board}: a board model answers for one board')
            if one.got.table is None:
                raise ValueError(f'{one.name!r} carries no objective and is fielded at {board} '
                                 'as a board model: it is the EV model under another name')

    def at(self, state) -> Solved:
        """Which model answers here: the one solved at this board, or the blind one."""
        return self.held.get(tuple(state.scores), self.blind)

    def covers(self) -> tuple:
        """The boards this field is board-aware at, which is what a measurement has to state."""
        return tuple(sorted(self.held))

    def throws(self, state) -> dict:
        """The board's own model, or the blind one where the walk has not been."""
        return self.at(state).throws(state)

    def lays(self, state) -> dict:
        """The same dispatch as `throws`, so one hand cannot be priced by two models."""
        return self.at(state).lays(state)
