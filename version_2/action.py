# possible actions the player can take
import itertools
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from version_2 import card

rank_combos = [tuple(sorted(el)) for el in itertools.product(range(13), repeat=4)]
rank_combos = sorted(set(rank_combos))
RANK_COMBO_INDEXES = dict(enumerate(rank_combos))

class ActionType(Enum):
    PASS = 0
    PLAY = 1

@dataclass
class Action:
    is_dealer: bool
    action_type: ActionType
    # null if passing
    rank: Optional[int] = None
    # how many different options we had when making this decision, 1 if passing
    num_options: int = 1

@dataclass
class ActionSequence:
    dealer_rank_index: int
    non_dealer_rank_index: int
    actions: list[Action]

    def to_decision_ints(self) -> set[int]:
        """
        Return a set of possible expansions for this action sequence
        :return:
        """
        decisions_as_ints = set()

        dealer_int = 0
        dealer_index = 0
        non_dealer_int = 0
        non_dealer_index = 0

        turn_int = 0
        pass_play_int = 0

        for i, action in enumerate(self.actions):
            turn_int += int(action.is_dealer) << i
            pass_play_int += int(action.action_type.value) << i
            if action.action_type == ActionType.PLAY:
                if action.is_dealer:
                    dealer_int += action.rank << (dealer_index * 4)
                    dealer_index += 1
                    dealer_state_int = self.dealer_rank_index
                else:
                    non_dealer_int = action.rank | (non_dealer_index * 4)
                    non_dealer_index += 1
                    dealer_state_int = self.non_dealer_rank_index

                # if there are meaningful decisions left to make (i.e., more than one type of rank left)
                if action.num_options > 1:
                    decision_int = (
                        (dealer_state_int << 33) |
                        (int(action.is_dealer) << 32) |
                        (dealer_int << 16) |
                        non_dealer_int
                    )
                    decisions_as_ints.add(decision_int)

        return decisions_as_ints

def get_all_expansions(
        dealer_ranks: list[int],
        non_dealer_ranks: list[int],
        cur_total: int=0,
        dealer_can_play=True,
        non_dealer_can_play=True,
        dealer_to_act: bool=True
) -> list[list[Action]]:
    """
    Return all possible expansions of the game from a specified starting point of ranks

    Returns:
        list of elements where each element is the series of [[rank, is_dealer], ...] sequences of possible events
    """
    # out of cards, base case
    if len(dealer_ranks) == 0 and len(non_dealer_ranks) == 0:
        return [[]]
    # reset the count
    elif not dealer_can_play and not non_dealer_can_play:
        return get_all_expansions(
                dealer_ranks,
                non_dealer_ranks,
                cur_total=0,
                dealer_can_play=True,
                non_dealer_can_play=True,
                dealer_to_act=not dealer_to_act
            )

    cur_ranks = dealer_ranks if dealer_to_act else non_dealer_ranks
    unique_ranks = set([rank for rank in cur_ranks if card.VALUES[rank] + cur_total <= 31])
    if not unique_ranks:
        expansions = []
        cur_expansions = get_all_expansions(
            dealer_ranks,
            non_dealer_ranks,
            cur_total=cur_total,
            # if it wsa the dealer's turn, then the dealer can not play
            dealer_can_play=dealer_can_play and not dealer_to_act,
            # if it was the non_dealer's turn, then the non_dealer can not play
            non_dealer_can_play=non_dealer_can_play and dealer_to_act,
            dealer_to_act=not dealer_to_act
        )
        pass_action = Action(dealer_to_act, ActionType.PASS, rank=None, num_options=1)
        expansions.extend([[pass_action] + expansion for expansion in cur_expansions])
        return expansions

    expansions = []
    for rank in unique_ranks:
        value = card.VALUES[rank]
        rank_index = cur_ranks.index(rank)
        updated_ranks = cur_ranks[:rank_index] + cur_ranks[rank_index + 1:]
        cur_expansions = get_all_expansions(
            # updated card ranks and values
            dealer_ranks if not dealer_to_act else updated_ranks,
            non_dealer_ranks if dealer_to_act else updated_ranks,
            cur_total=cur_total + value,
            # check for being able to play comes later
            dealer_can_play=dealer_can_play,
            non_dealer_can_play=non_dealer_can_play,
            # next turn
            dealer_to_act=not dealer_to_act
        )
        play_action = Action(dealer_to_act, ActionType.PLAY, rank=rank, num_options=len(unique_ranks))
        if cur_expansions:
            expansions.extend([[play_action] + expansion for expansion in cur_expansions])
        else:
            expansions.append([play_action])

    return expansions