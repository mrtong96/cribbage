import itertools

# Actually try to represent each decision play node.
rank_combos = [tuple(sorted(el)) for el in itertools.product(range(13), repeat=4)]
rank_combos = sorted(set(rank_combos))
RANK_COMBO_INDEXES = dict(enumerate(rank_combos))

class PlayNode():
    def __init__(
            self,
            # whether you are the dealer
            is_dealer: bool,
            rank_combo_index: int,
            # list of remaining ranks to play
            remaining_node_ranks: tuple[int, ...],
            max_dealer_value: int = 10,
            max_non_dealer_value: int = 10,

    ):
        self.is_dealer = is_dealer
        self.rank_combo_index = rank_combo_index
        self.node_ranks = remaining_node_ranks
        self.unique_node_ranks = set(remaining_node_ranks)
        self.max_dealer_value = max_dealer_value
        self.max_non_dealer_value = max_non_dealer_value
        self.children_nodes: list[PlayNode] = []

    def update_children_nodes(self, all_children_nodes: set['PlayNode']):
        """
        Need some way of building all of the children nodes recursively
        """
        pass

    def __hash__(self):
        """
        Used so we can get children nodes
        """
        important_args = (
            self.is_dealer,
            self.rank_combo_index,
            self.node_ranks,
            self.max_dealer_value,
            self.max_non_dealer_value
        )
        return hash(important_args)

    def __eq__(self, other):
        return (
                self.is_dealer == other.is_dealer
                and self.rank_combo_index == other.rank_combo_index
                and self.node_ranks == other.node_ranks
                and self.max_dealer_value == other.max_dealer_value
                and self.max_non_dealer_value == other.max_non_dealer_value
        )

x = {PlayNode(True, 0, (1, 2, 3))}

x = list(x)
print(x[0] == PlayNode(True, 0, (1, 2, 3)))
print(PlayNode(True, 0, (1, 2, 3)) in set(x))