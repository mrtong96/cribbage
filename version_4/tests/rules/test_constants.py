"""
The build-once cache for rules-derived tables (DESIGN.md §7.3, §7.3.2).

The asymmetry is the whole design: a **missing** constant is built on demand, a **stale** one
raises. The first case is a fresh checkout; the second means the rules moved under an artifact and
somebody should decide what that invalidates rather than paying for a silent rebuild.

That guard has already earned itself. Adding three lookup helpers to `cards.py` changed the digest
and refused every M2 constant — the numbers turned out byte-identical on rebuild, but the mechanism
correctly declined to assume so.
"""
import numpy as np
import pytest

from version_4.src.rules.build import rules_build
from version_4.src.rules.constants import BUILD_KEY, CONSTANTS, cached, load, path_for, store


def test_a_stored_constant_carries_its_build():
    """§7.3.2's first row, enforced on every read rather than documented in a README."""
    with np.load(path_for('peg_limits'), allow_pickle=False) as data:
        assert str(data[BUILD_KEY]) == rules_build()


def test_every_cached_constant_agrees_with_the_running_rules():
    """A single stale artifact would make figures from it incomparable with everything else."""
    for name in ('peg_limits', 'show_limits', 'crib_limits', 'show_table'):
        loaded = load(name)
        assert loaded, name


def test_a_missing_constant_is_built_rather_than_demanded():
    """The fresh-checkout case: absence is not an error."""
    marker = {'built': False}

    def build():
        marker['built'] = True
        return {'value': np.arange(4)}

    name = '_probe_missing'
    path_for(name).unlink(missing_ok=True)
    try:
        arrays = cached(name, build, verbose=False)
        assert marker['built'] and arrays['value'].tolist() == [0, 1, 2, 3]
    finally:
        path_for(name).unlink(missing_ok=True)


def test_a_stale_constant_raises_rather_than_rebuilding():
    """
    The other half of the asymmetry. Silently rebuilding would hide that the rules moved, which
    §3.7 says invalidates comparisons rather than merely dating them.
    """
    name = '_probe_stale'
    path = path_for(name)
    CONSTANTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, value=np.arange(3),
                        **{BUILD_KEY: np.array('not-the-current-build')})
    try:
        with pytest.raises(Exception, match='(?i)stale|build'):
            load(name)
    finally:
        path.unlink(missing_ok=True)


def test_stored_arrays_survive_the_round_trip():
    name = '_probe_round_trip'
    try:
        store(name, first=np.arange(5), second=np.ones((2, 3)))
        loaded = load(name)
        assert loaded['first'].tolist() == [0, 1, 2, 3, 4]
        assert loaded['second'].shape == (2, 3)
    finally:
        path_for(name).unlink(missing_ok=True)
