"""
Hand-derived scoring cases, checked against the ACC (American Cribbage Congress) rules.

This file is deliberately pure data with no imports from `version_3.core`, so the expected
values can be reviewed on their own. Every case carries the arithmetic that produced it —
if a test fails, check the comment before you change the number.

Rules being encoded (ACC Rule 2.1, "The Show"):
    fifteens  each distinct subset summing to 15 (A=1, face cards = 10)      2 pts each
    pairs     each distinct pair of equal RANK (trips = 3 pairs = 6, quad = 6 pairs = 12)
    runs      each distinct run of 3+ consecutive RANKS                      1 pt per card
    flush     4 hand cards of one suit = 4; +1 if the starter matches = 5.
              In the crib ONLY the 5-card flush counts; a 4-card crib flush scores 0.
    nobs      a Jack in the hand/crib whose suit matches the starter         1 pt
    his heels the starter itself being a Jack, 2 pts to the DEALER. This is scored at the
              cut, before pegging, and is NOT part of the show. It must not appear in
              `score_show`; see `HIS_HEELS_STARTERS`.
"""
from dataclasses import dataclass, field

RANKS = 'A23456789TJQK'
SUITS = 'CSDH'


def rank_of(card_str: str) -> int:
    """'K' or 'KH' -> 12."""
    return RANKS.index(card_str[0])


@dataclass(frozen=True)
class ShowCase:
    name: str
    hand: tuple[str, ...]      # 4 cards, 'RankSuit'
    starter: str
    is_crib: bool
    fifteens: int
    pairs: int
    runs: int
    flush: int
    nobs: int

    @property
    def total(self) -> int:
        return self.fifteens + self.pairs + self.runs + self.flush + self.nobs


SHOW_CASES: list[ShowCase] = [
    # ------------------------------------------------------------------ the famous ones
    ShowCase(
        # The perfect hand. Four 5s + a Jack, starter matching the Jack's suit.
        # fifteens: (5,5,5) x C(4,3)=4  +  (5,J) x 4  = 8 fifteens = 16
        # pairs:    four 5s -> C(4,2) = 6 pairs = 12
        # nobs:     JH vs starter 5H -> suits match = 1
        name='perfect_29',
        hand=('5C', '5D', '5S', 'JH'), starter='5H', is_crib=False,
        fifteens=16, pairs=12, runs=0, flush=0, nobs=1,
    ),
    ShowCase(
        # Four 5s with a 10-value starter: the best hand without nobs.
        # This is the case that exposes version_2's fifteens bug: total value is 30, so a
        # 2-card fifteen (5,J) and its 3-card complement (5,5,5) are BOTH fifteens. v2 used
        # `elif` and scored only 8 of the 16 fifteen points.
        # fifteens: (5,5,5) x 4 + (5,J) x 4 = 8 fifteens = 16
        # pairs:    12.   nobs: no Jack in hand -> 0
        # his heels is NOT counted here even though the starter is a Jack.
        name='four_fives_28',
        hand=('5C', '5D', '5S', '5H'), starter='JC', is_crib=False,
        fifteens=16, pairs=12, runs=0, flush=0, nobs=0,
    ),

    # ------------------------------------------------------------------ runs
    ShowCase(
        # Exposes version_2's run bug: after a gap in the ranks its accumulator resets to 0
        # instead of 1, so the 3-4-5 run is missed entirely (v2 scores this hand 4, not 7).
        # ranks A,3,4,5,K -> run 3-4-5 = 3
        # fifteens: (5,K)=15 and (A,4,K)=15 -> 2 fifteens = 4
        name='run_after_gap',
        hand=('AC', '3D', '4S', '5H'), starter='KC', is_crib=False,
        fifteens=4, pairs=0, runs=3, flush=0, nobs=0,
    ),
    ShowCase(
        # Same bug, plus the run-multiplicity reset. ranks A,3,3,4,5
        # runs:     3-4-5 with two 3s -> double run of 3 = 6
        # pairs:    the two 3s = 2
        # fifteens: (3,3,4,5) = 15 -> 1 fifteen = 2
        name='double_run_after_gap',
        hand=('AC', '3D', '3S', '4H'), starter='5C', is_crib=False,
        fifteens=2, pairs=2, runs=6, flush=0, nobs=0,
    ),
    ShowCase(
        # ranks 4,5,5,6,6 -> the classic 24 hand.
        # runs:     4-5-6 with two 5s and two 6s -> 1*2*2 = 4 runs of 3 = 12
        # pairs:    5,5 and 6,6 = 4
        # fifteens: (4,5,6) x 2x2 = 4 fifteens = 8
        name='double_double_run_24',
        hand=('4C', '5D', '5S', '6H'), starter='6C', is_crib=False,
        fifteens=8, pairs=4, runs=12, flush=0, nobs=0,
    ),
    ShowCase(
        # ranks 2,3,3,4,4 -> quadruple run with no fifteens (total value 16).
        # runs:     2-3-4 x 2 x 2 = 12.   pairs: 3,3 and 4,4 = 4
        name='double_double_run_no_fifteens',
        hand=('2C', '3D', '3S', '4H'), starter='4C', is_crib=False,
        fifteens=0, pairs=4, runs=12, flush=0, nobs=0,
    ),
    ShowCase(
        # A run of 5 scores 5, not 3+3+3.
        # fifteens: (3,5,7) and (4,5,6) -> 2 fifteens = 4
        name='run_of_five',
        hand=('3C', '4D', '5S', '6H'), starter='7C', is_crib=False,
        fifteens=4, pairs=0, runs=5, flush=0, nobs=0,
    ),

    # ------------------------------------------------------------------ flushes
    ShowCase(
        # 4-card flush in the hand, starter off-suit -> 4.
        # fifteens: (6,9) and (2,4,9) -> 2 fifteens = 4
        name='hand_flush_four',
        hand=('2H', '4H', '6H', '9H'), starter='KC', is_crib=False,
        fifteens=4, pairs=0, runs=0, flush=4, nobs=0,
    ),
    ShowCase(
        # Identical cards as a CRIB: a 4-card crib flush scores nothing.
        name='crib_flush_four_scores_zero',
        hand=('2H', '4H', '6H', '9H'), starter='KC', is_crib=True,
        fifteens=4, pairs=0, runs=0, flush=0, nobs=0,
    ),
    ShowCase(
        # 5-card flush DOES count in the crib.
        # ranks 2,4,6,9,8 -> fifteens (6,9) and (2,4,9) = 2 fifteens = 4
        # runs: 8,9 adjacent but only length 2 -> 0
        name='crib_flush_five',
        hand=('2H', '4H', '6H', '9H'), starter='8H', is_crib=True,
        fifteens=4, pairs=0, runs=0, flush=5, nobs=0,
    ),

    # ------------------------------------------------------------------ nobs
    ShowCase(
        # Nothing at all except nobs. values 10,2,4,6,8 (total 30) make no fifteen;
        # ranks J,2,4,6,8 make no run or pair.
        name='nobs_only',
        hand=('JH', '2C', '4D', '6S'), starter='8H', is_crib=False,
        fifteens=0, pairs=0, runs=0, flush=0, nobs=1,
    ),
    ShowCase(
        # Same hand, starter suit does not match the Jack -> no nobs, and a 0-point hand.
        name='nobs_suit_mismatch',
        hand=('JH', '2C', '4D', '6S'), starter='8C', is_crib=False,
        fifteens=0, pairs=0, runs=0, flush=0, nobs=0,
    ),
    ShowCase(
        # Nobs counts in the crib too.
        name='nobs_in_crib',
        hand=('JH', '2C', '4D', '6S'), starter='8H', is_crib=True,
        fifteens=0, pairs=0, runs=0, flush=0, nobs=1,
    ),

    # ------------------------------------------------------------------ pairs / misc
    ShowCase(
        # pairs: three 7s = 6.  fifteens: (7,8) x 3 = 3 fifteens = 6.
        # runs: ranks 7,7,7,8,K -> 7-8 is only length 2 -> 0
        name='trips_plus_fifteens',
        hand=('7C', '7D', '7S', '8H'), starter='KC', is_crib=False,
        fifteens=6, pairs=6, runs=0, flush=0, nobs=0,
    ),
    ShowCase(
        # values 2,4,6,8,10 (total 30): every subset is even, so no fifteen is possible.
        # ranks 2,4,6,8,K: no run, no pair. Mixed suits, no Jack.
        name='zero_hand',
        hand=('2C', '4D', '6S', '8H'), starter='KC', is_crib=False,
        fifteens=0, pairs=0, runs=0, flush=0, nobs=0,
    ),
]

# `score_show` must never include these; the dealer scores them at the cut instead.
HIS_HEELS_STARTERS = [('JC', 2), ('JH', 2), ('5H', 0), ('KS', 0)]

# Scores that no 5-card cribbage hand can produce. Used by the exhaustive (slow) test.
IMPOSSIBLE_SHOW_SCORES = {19, 25, 26, 27}
MAX_SHOW_SCORE = 29


# ======================================================================================
# Pegging (ACC Rule 2.2, "The Play")
# ======================================================================================

@dataclass(frozen=True)
class PlayScoreCase:
    """One card played onto a pile. `pile` is the ranks played since the last reset."""
    name: str
    pile: tuple[str, ...]
    expected: int
    why: str


PLAY_SCORE_CASES: list[PlayScoreCase] = [
    PlayScoreCase('fifteen_two', ('7', '8'), 2, 'count 15'),
    PlayScoreCase('ten_and_five', ('T', '5'), 2, 'count 15'),
    PlayScoreCase('pair', ('5', '5'), 2, 'pair'),
    PlayScoreCase('trips_and_fifteen', ('5', '5', '5'), 8, 'trips 6 + count 15'),
    PlayScoreCase('quad', ('5', '5', '5', '5'), 12, 'four of a kind, count 20'),
    PlayScoreCase('run_of_three', ('3', '4', '5'), 3, 'run 3-4-5'),
    PlayScoreCase('run_out_of_order', ('3', '4', '2'), 3, 'a run counts in any order'),
    PlayScoreCase('run_of_four_descending', ('6', '5', '4', '3'), 4, 'run 3-4-5-6, count 18'),
    PlayScoreCase(
        'run_resumes_after_duplicate', ('3', '4', '3', '5'), 5,
        'last three are 4,3,5 -> run of 3; the full window has a duplicate 3 so it is not a '
        'run of 4. count is 15 -> +2',
    ),
    PlayScoreCase('pair_breaks_run', ('2', '3', '4', '4'), 2, 'trailing 4,4 is a pair; no run'),
    PlayScoreCase('run_of_five_and_fifteen', ('A', '2', '3', '4', '5'), 7, 'run of 5 + count 15'),
    PlayScoreCase('face_run', ('J', 'Q', 'K'), 3, 'J-Q-K are distinct ranks, count 30'),
    PlayScoreCase(
        'no_rank_wraparound', ('J', 'Q', 'K', 'A'), 2,
        'count 31 scores 2; Q-K-A is NOT a run, ranks do not wrap',
    ),
    PlayScoreCase('thirty_one', ('T', 'T', 'T', 'A'), 2, 'count 31, and A does not pair a T'),
    PlayScoreCase('trips_of_kings', ('K', 'K', 'K'), 6, 'trips, count 30'),
    PlayScoreCase('lead_scores_nothing', ('4',), 0, 'a single card never scores'),
]


@dataclass(frozen=True)
class PeggingHandCase:
    """A full pegging hand played out with an explicit, forced sequence."""
    name: str
    dealer: tuple[str, ...]
    non_dealer: tuple[str, ...]
    # (seat, rank) in order. seat 1 = dealer, seat 0 = non-dealer. Non-dealer always leads.
    plays: tuple[tuple[int, str], ...]
    dealer_points: int
    non_dealer_points: int
    why: str = field(default='')


NON_DEALER, DEALER = 0, 1

PEGGING_HAND_CASES: list[PeggingHandCase] = [
    PeggingHandCase(
        name='last_card_only',
        dealer=('2', '2', '2', '2'), non_dealer=('A', 'A', 'A', 'A'),
        plays=(
            (NON_DEALER, 'A'), (DEALER, '2'), (NON_DEALER, 'A'), (DEALER, '2'),
            (NON_DEALER, 'A'), (DEALER, '2'), (NON_DEALER, 'A'), (DEALER, '2'),
        ),
        dealer_points=1, non_dealer_points=0,
        why='alternating ranks never pair; counts run 1,3,4,6,7,9,10,12 so no 15 or 31. '
            'The dealer plays the last card for 1.',
    ),
    PeggingHandCase(
        name='go_then_opponent_leads',
        dealer=('K', 'K'), non_dealer=('K', 'K'),
        plays=(
            (NON_DEALER, 'K'),   # count 10
            (DEALER, 'K'),       # count 20, pair -> dealer +2
            (NON_DEALER, 'K'),   # count 30, trips -> non-dealer +6
            # dealer holds a K and cannot reach 31; non-dealer is out. Neither can play, so
            # the last player to have played (non-dealer) scores 1 for the go.
            (DEALER, 'K'),       # count resets, the player who did NOT play last leads
        ),
        dealer_points=3, non_dealer_points=7,
        why='dealer 2 (pair) + 1 (last card) = 3; non-dealer 6 (trips) + 1 (go) = 7',
    ),
    PeggingHandCase(
        name='thirty_one_scores_two_not_a_go',
        dealer=('T', 'T', 'J'), non_dealer=('A',),
        plays=(
            (NON_DEALER, 'A'),   # count 1
            (DEALER, 'T'),       # count 11
            # non-dealer is out and says go; the dealer keeps playing while able
            (DEALER, 'T'),       # count 21, pair -> dealer +2
            (DEALER, 'J'),       # count 31 -> dealer +2
        ),
        dealer_points=4, non_dealer_points=0,
        why='31 scores 2 INSTEAD of the go/last-card point, so the dealer gets 2+2, not 2+2+1',
    ),
    PeggingHandCase(
        name='thirty_one_mid_hand_then_reset',
        dealer=('A', 'T', 'T'), non_dealer=('T', 'T'),
        plays=(
            (NON_DEALER, 'T'),   # count 10
            (DEALER, 'T'),       # count 20, pair -> dealer +2
            (NON_DEALER, 'T'),   # count 30, trips -> non-dealer +6
            (DEALER, 'A'),       # count 31 -> dealer +2, count resets
            # after 31 the opponent of the player who reached it leads; the non-dealer is
            # out, so the dealer simply plays on. No go point is due: a go needs BOTH stuck.
            (DEALER, 'T'),       # count 10, then the hand ends -> dealer +1 last card
        ),
        dealer_points=5, non_dealer_points=6,
        why='dealer 2 (pair) + 2 (31) + 1 (last card); non-dealer 6 (trips)',
    ),
    PeggingHandCase(
        name='no_wraparound_and_last_card',
        dealer=('K', '2'), non_dealer=('K', 'A'),
        plays=(
            (NON_DEALER, 'K'),   # count 10
            (DEALER, 'K'),       # count 20, pair -> dealer +2
            (NON_DEALER, 'A'),   # count 21, K-K-A is not a run (duplicate, and no wrap)
            (DEALER, '2'),       # count 23, K-A-2 is not a run -> dealer +1 last card
        ),
        dealer_points=3, non_dealer_points=0,
        why='exercises that ranks do not wrap K -> A -> 2 during the play',
    ),
]
