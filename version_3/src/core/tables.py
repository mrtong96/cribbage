"""
Build-once / cache-to-disk layer for the expensive tables (DESIGN.md §7.1).

Every table here is a pure function of the rules, so it is built once and reloaded forever
after. version_2 already worked this way; what is added is a single accessor per table, so
nothing in the codebase builds one of these by accident, and a `rebuild` switch for when a
scoring fix invalidates a cached artifact.

Note the ordering constraint in `discard_pairs`: node construction and serving must agree on
the order of the 15 discards or a solved policy names the wrong cards (§5.6).
"""
import itertools
import pickle
import time
from pathlib import Path

import numpy as np

from version_3.src.core import cards, pairs, scoring

RESOURCES = Path(__file__).resolve().parents[2] / 'resources'

#: The model whose artefacts are used when none is named.
DEFAULT_MODEL = 'tabular'


def model_dir(name: str = DEFAULT_MODEL) -> Path:
    """
    Where one model's outputs live: `resources/<name>/`.

    `resources/` itself holds only what every model shares — the rules-derived tables and the
    963k-node table, which depend on nothing but the deck. Anything downstream of a *policy*
    goes in a per-model directory: the trained policy, the `peg_ev` it produces, the stage-1
    solution that consumed that `peg_ev`, and (§6.8) the δ₂-versus-episodes curves the bake-off
    compares. Those are all model-specific by construction, so sharing one namespace would have
    the tabular and torch runs silently overwriting each other.
    """
    path = RESOURCES / name
    path.mkdir(parents=True, exist_ok=True)
    return path

#: the one enumeration of C(6,2) discards. Shared, never re-derived (§5.6).
DISCARD_PAIRS: tuple[tuple[int, int], ...] = tuple(itertools.combinations(range(6), 2))
NUM_DISCARDS = len(DISCARD_PAIRS)  # 15


def _path(name: str, suffix: str) -> Path:
    RESOURCES.mkdir(parents=True, exist_ok=True)
    return RESOURCES / f'{name}{suffix}'


def _cached(name: str, build, rebuild: bool = False, verbose: bool = True):
    """Load `name` from resources/, or build and store it."""
    npy, pkl = _path(name, '.npy'), _path(name, '.pkl')

    if not rebuild:
        if npy.exists():
            return np.load(npy)
        if pkl.exists():
            with pkl.open('rb') as handle:
                return pickle.load(handle)

    started = time.perf_counter()
    value = build()
    if verbose:
        print(f'built {name} in {time.perf_counter() - started:.1f}s')

    if isinstance(value, np.ndarray):
        np.save(npy, value)
    else:
        with pkl.open('wb') as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return value


# --------------------------------------------------------------------------------------
# accessors
# --------------------------------------------------------------------------------------

def card_pair_matrix_counts(rebuild: bool = False) -> np.array:
    """(64, 169) — how many C(52,2) pairs contain each card, per class."""
    return _cached('card_pair_matrix_counts', pairs.build_card_pair_matrix_counts, rebuild)


def pair_vector_counts(rebuild: bool = False) -> np.array:
    """(169,) — how many of the 1326 pairs land in each class. Sums to 1326."""
    return _cached(
        'pair_vector_counts',
        lambda: pairs.build_vector_counts(card_pair_matrix_counts()),
        rebuild,
    )


def four_card_rotation_mapping(rebuild: bool = False) -> dict:
    """C(52,4) = 270,725 card tuples -> dense rotation id."""
    return _cached(
        'four_card_rotation_mapping',
        lambda: cards.build_card_rotation_mapping(4),
        rebuild,
    )


def four_card_score_vector(is_crib: bool, rebuild: bool = False) -> np.array:
    """Mean show score per 4-card rotation class, over the 48 possible starters."""
    name = 'four_card_crib_scores' if is_crib else 'four_card_hand_scores'
    return _cached(
        name,
        lambda: scoring.build_four_card_score_mapping(four_card_rotation_mapping(), is_crib=is_crib),
        rebuild,
    )


def crib_pair_score_matrix(rebuild: bool = False) -> np.array:
    """(169, 169) — mean crib score given my discard class and theirs."""
    return _cached(
        'crib_pair_score_matrix',
        lambda: scoring.build_card_pair_score_matrix(
            four_card_rotation_mapping(), four_card_score_vector(is_crib=True)
        ),
        rebuild,
    )


def build_all(rebuild: bool = False) -> None:
    """Warm every cache. Safe to re-run; the point is to pay the cost deliberately."""
    card_pair_matrix_counts(rebuild)
    pair_vector_counts(rebuild)
    four_card_rotation_mapping(rebuild)
    four_card_score_vector(is_crib=False, rebuild=rebuild)
    four_card_score_vector(is_crib=True, rebuild=rebuild)
    crib_pair_score_matrix(rebuild)


if __name__ == '__main__':
    build_all()
