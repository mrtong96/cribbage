"""
Build-once, cache-to-disk for rules-derived constants (DESIGN.md §7.3).

Some facts about cribbage are pure functions of the rules and expensive to compute — the
exhaustive pegging maxima take minutes. v3 cached these too, with a manual `rebuild` switch "for
when a scoring fix invalidates a cached artifact"; v4 **detects it instead**, because §7.3.2 makes
the rules build part of every artifact and §3.7 says a figure from another build is *incomparable*
rather than merely dated.

So a stale constant raises, with the command to regenerate it. Nobody has to remember.

Everything here is a function of the deck and the rules alone, which is why it lives in
`resources/constants/` rather than in a per-model directory: no policy, no kernel and no training
run can change any of it.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from version_4.src.rules.build import rules_build

#: rules-derived constants, shared by every model and every run
CONSTANTS = Path(__file__).resolve().parents[2] / 'resources' / 'constants'

#: the field each artifact carries so staleness is detectable rather than assumed away
BUILD_KEY = '_rules_build'


class StaleConstant(ValueError):
    """
    A cached constant was computed under different rules.

    Raised rather than silently recomputed: recomputation can take minutes, and silently *using*
    it would be worse — it would mean comparing numbers across two rules engines as though they
    were one measurement, which is the failure §3.7 exists to prevent.
    """


def path_for(name: str) -> Path:
    return CONSTANTS / f'{name}.npz'


def load(name: str) -> dict[str, np.ndarray]:
    """Load a constant, checking the build that produced it."""
    path = path_for(name)
    if not path.exists():
        raise FileNotFoundError(
            f'{path} is missing. Build it with `python -m version_4.src.rules.limits`.'
        )
    with np.load(path, allow_pickle=False) as data:
        stored = str(data[BUILD_KEY])
        if stored != rules_build():
            raise StaleConstant(
                f'{name} was computed under rules build {stored}; the rules now running are '
                f'{rules_build()}. Per §3.7 these are incomparable rather than merely dated. '
                f'Regenerate with `python -m version_4.src.rules.limits`.'
            )
        return {key: data[key] for key in data.files if key != BUILD_KEY}


def store(name: str, **arrays: np.ndarray) -> Path:
    """Write a constant with its provenance stamped in (§7.3.2)."""
    CONSTANTS.mkdir(parents=True, exist_ok=True)
    path = path_for(name)
    np.savez_compressed(path, **arrays, **{BUILD_KEY: np.array(rules_build())})
    return path


def cached(
    name: str,
    build: Callable[[], dict[str, np.ndarray]],
    rebuild: bool = False,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """
    Load `name`, or compute and store it.

    A *missing* constant is built on demand; a *stale* one raises. The asymmetry is deliberate:
    the first case is a fresh checkout, the second means the rules changed under an artifact and
    somebody should decide what that invalidates rather than paying for a silent rebuild.
    """
    if not rebuild:
        try:
            return load(name)
        except FileNotFoundError:
            pass

    started = time.perf_counter()
    arrays = build()
    path = store(name, **arrays)
    if verbose:
        print(f'built {name} in {time.perf_counter() - started:.0f}s -> {path}')
    return arrays
