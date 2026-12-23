"""
A stored table refuses to outlive what it was keyed to (M10, DESIGN.md §4.2, §6.7).

M10's acceptance is two clauses. Swapping a distribution without touching a kernel is covered in
`test_belief.py`; this is the other -- that the distribution **travels in the digest**, so a
re-solved model refuses a stale table rather than serving it.

Two things can go stale underneath a boundary and neither shows in a filename:

  * **the enumeration**, because the leaf values sit in window order, and §6.7 opens on a table
    keyed on positions answering every lookup with another position's answer;
  * **the belief**, because the values are the tail solved against one distribution, and under
    another they are a different model's numbers.

`keyed_to` covers both. The digest is over the belief's *contents* rather than its name, which is
the distinction §4.2 draws from version_5: keyed "to the belief itself rather than to the name of
the model it came from".
"""
import numpy as np
import pytest

from version_6.src.model import belief, boundary, window
from version_6.src.rules.size import CRAMPED, NARROW, STANDARD as S
from version_6.src.store import artifact


@pytest.fixture
def table(tmp_path):
    """A stand-in for the boundary: the digest is what is under test, not the payload."""
    return tmp_path / 'boundary.npz', {'values': np.arange(12, dtype=np.int8)}


def test_the_enumeration_has_a_digest_that_moves_when_it_does():
    """Stable across calls, and different for a different size or depth."""
    four = window.digest(S, 4)
    assert window.digest(S, 4) == four
    assert window.digest(S, 5) != four
    assert window.digest(NARROW, 4) != four
    assert window.digest(CRAMPED, 4) != four


def test_the_enumeration_digest_covers_every_field_of_a_node_key():
    """
    Not just the node count. Two windows with the same number of nodes laid out differently must
    not share a digest, or a renumbering passes unnoticed -- which is the whole failure.
    """
    assert len(window.build(NARROW, 4)[0]) == len(window.build(S, 4)[0])
    assert window.digest(NARROW, 4) != window.digest(S, 4)


def test_a_belief_is_digested_by_its_contents_and_not_its_name():
    """
    **The distinction §4.2 draws.** The name is an in-process cache key and may stand for the
    contents by construction; a stored table outlives that promise, so the digest reads the weights.
    """
    one = belief.Belief({(0, 1): 1.0, (2, 3): 2.0}, 'alpha')
    same = belief.Belief({(2, 3): 2.0, (0, 1): 1.0}, 'beta')
    other = belief.Belief({(0, 1): 1.0, (2, 3): 2.5}, 'alpha')
    assert one.digest() == same.digest(), 'the name differs and the contents do not'
    assert one.digest() != other.digest(), 'the name matches and a weight moved'


def test_a_belief_digest_does_not_depend_on_insertion_order():
    """Canonical, because a dict's order must not reach a hash that has to match across machines."""
    holdings = [(0, 1), (2, 5), (3, 3), (7, 9)]
    forward = belief.Belief({h: float(i) for i, h in enumerate(holdings)}, 'x')
    backward = belief.Belief({h: float(i) for i, h in reversed(list(enumerate(holdings)))}, 'x')
    assert forward.digest() == backward.digest()


def test_the_boundary_key_moves_with_either_input():
    """The window it indexes and the belief it assumed, and either one alone invalidates it."""
    weights = boundary.flat_weights(S)
    base = boundary.keyed_to(S, weights, 4)
    assert boundary.keyed_to(S, weights, 4) == base
    assert boundary.keyed_to(S, weights, 5) != base, 'a different enumeration'
    moved = list(weights)
    moved[2] = moved[2].copy()
    moved[2][0] = 2.0
    assert boundary.keyed_to(S, tuple(moved), 4) != base, 'a different belief'


def test_a_table_keyed_to_one_belief_is_refused_under_another(table):
    """**M10's acceptance, end to end.** Refused rather than served, which is the whole point."""
    path, arrays = table
    weights = boundary.flat_weights(S)
    artifact.save(path, arrays, generator=boundary.GENERATOR,
                  keyed_to=boundary.keyed_to(S, weights, 4), provides=('values',))

    got = artifact.load(path, generator=boundary.GENERATOR,
                        keyed_to=boundary.keyed_to(S, weights, 4), requires=('values',))
    assert np.array_equal(got.arrays['values'], arrays['values'])

    moved = list(weights)
    moved[1] = moved[1].copy()
    moved[1][3] = 0.0
    with pytest.raises(artifact.StaleArtifact):
        artifact.load(path, generator=boundary.GENERATOR,
                      keyed_to=boundary.keyed_to(S, tuple(moved), 4))


def test_a_table_keyed_to_one_enumeration_is_refused_against_another(table):
    """The §6.7 failure: positions mean nothing once the walk that numbered them has changed."""
    path, arrays = table
    weights = boundary.flat_weights(S)
    artifact.save(path, arrays, generator=boundary.GENERATOR,
                  keyed_to=boundary.keyed_to(S, weights, 4), provides=('values',))
    with pytest.raises(artifact.StaleArtifact):
        artifact.load(path, generator=boundary.GENERATOR,
                      keyed_to=boundary.keyed_to(S, weights, 5))


def test_a_stale_table_is_rebuilt_rather_than_raised_on_by_the_cache(table):
    """`cached` is a cache: a moved digest means do the work again, not fail."""
    path, arrays = table
    weights = boundary.flat_weights(S)
    artifact.save(path, arrays, generator=boundary.GENERATOR,
                  keyed_to=boundary.keyed_to(S, weights, 4), provides=('values',))
    calls = []

    def made():
        calls.append(1)
        return {'values': np.arange(5, dtype=np.int8)}

    got = artifact.cached(path, made, generator=boundary.GENERATOR,
                          keyed_to=boundary.keyed_to(S, weights, 5), requires=('values',))
    assert calls == [1] and len(got.arrays['values']) == 5
    artifact.cached(path, made, generator=boundary.GENERATOR,
                    keyed_to=boundary.keyed_to(S, weights, 5), requires=('values',))
    assert calls == [1], 'and the rebuilt one is current, so it is not rebuilt again'
