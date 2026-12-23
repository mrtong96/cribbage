"""
The sharded boundary build: what it stores, what it resumes, and what it refuses.

The properties worth testing here are not arithmetic -- `test_boundary.py` owns that. They are that
a shard read back is byte-for-byte the cell `of_cell` would have produced, that a killed run
resumes instead of restarting, and that a shard built against a different continuation reads as
not-done rather than being blended into the new run (§6.7).
"""
from __future__ import annotations

import numpy as np
import pytest

from version_5.src.model import boundary as bnd
from version_5.src.model import tail as tailmod
from version_5.src.model.head import holdings_of
from version_5.src.model.tabular import Tabular
from version_5.src.rules.size import MINI

#: small enough that a whole sweep runs in a test, with more than one shard in it
PER_SHARD = 2000

#: a cheaper tail than `bnd.TAIL`, so the fixture is not 40,000 episodes per test
SPEC = (2_000, 1.0, 3)


@pytest.fixture(scope='module')
def tail():
    model = Tabular(MINI)
    model.train(SPEC[0], temperature=SPEC[1], seed=SPEC[2])
    return tailmod.Tail(model)


@pytest.fixture(scope='module')
def swept(tmp_path_factory):
    root = tmp_path_factory.mktemp('sweep')
    return bnd.build(MINI, root, per_shard=PER_SHARD, spec=SPEC), root


def test_units_cover_every_leaf_exactly_once():
    from version_5.src.model import window

    nodes, _ = window.build(MINI)
    leaves = {i for i, node in enumerate(nodes) if node.leaf}
    seen = [at for unit in bnd.units(MINI) for at in unit.leaves]
    assert sorted(seen) == sorted(leaves)
    assert len(seen) == len(set(seen))


def test_units_dedup_only_identical_continuations():
    """Two leaves share a unit only if all four resume fields *and* both awards agree."""
    for unit in bnd.units(MINI):
        assert len(set(unit.leaves)) == len(unit.leaves)
    keys = [(u.series, u.count, u.turn, u.last, u.carried, u.order) for u in bnd.units(MINI)]
    assert len(keys) == len(set(keys))


def test_units_are_enumerated_in_a_fixed_order():
    """A shard is named by index into this list, so two enumerations must agree exactly."""
    assert bnd.units(MINI) == bnd.units(MINI)


def test_shards_partition_the_units():
    over = bnd.units(MINI)
    spans = bnd.shards(over, PER_SHARD)
    assert spans[0][0] == 0 and spans[-1][1] == len(over)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_a_stored_cell_is_the_cell_of_cell_returns(swept, tail):
    """The whole contract. A shard is a container, not a second implementation (§6.5)."""
    got, root = swept
    over = bnd.units(MINI)
    rng = np.random.default_rng(0)
    checked = 0
    for key in sorted(path.stem for path in root.glob('shard*.npz')):
        shard = bnd.read(root, key, MINI, spec=SPEC)
        for at, unit in enumerate(over[int(shard.unit[0]):int(shard.unit[-1]) + 1]):
            rows = holdings_of(MINI, unit.laid[0])
            cols = holdings_of(MINI, unit.laid[1])
            base, n = int(shard.begin[at]), len(rows) * len(cols)
            for pick in rng.choice(n, size=min(6, n), replace=False):
                mine, theirs = rows[int(pick) // len(cols)], cols[int(pick) % len(cols)]
                want = bnd.of_cell(*tailmod.cards_for(mine, theirs, MINI), MINI, tail=tail,
                                   node=unit, carried=unit.carried,
                                   order=np.asarray(unit.order))
                have = shard.at(base + int(pick))
                assert np.array_equal(want.pone, have.pone)
                assert np.array_equal(want.dealer, have.dealer)
                assert want.weight == pytest.approx(have.weight)
                width = min(want.ladder.shape[1], have.ladder.shape[1])
                assert np.array_equal(want.ladder[:, :width], have.ladder[:, :width])
                checked += 1
    assert checked > 100


def test_the_sweep_counts_every_cell(swept):
    got, _ = swept
    assert got.cells == sum(unit.cells for unit in bnd.units(MINI))
    assert got.resumed == 0


def test_a_shard_locates_its_units(swept):
    got, root = swept
    over = bnd.units(MINI)
    key = sorted(path.stem for path in root.glob('shard*.npz'))[0]
    shard = bnd.read(root, key, MINI, spec=SPEC)
    for at in shard.unit:
        first, stop = shard.of_unit(int(at))
        assert stop - first == over[int(at)].cells
    with pytest.raises(KeyError):
        shard.of_unit(int(shard.unit[-1]) + 1)


def test_a_resumed_run_rebuilds_only_what_is_missing(tmp_path):
    part = bnd.build(MINI, tmp_path, per_shard=PER_SHARD, spec=SPEC, limit=10)
    assert part.resumed == 0 and part.cells > 0

    whole = bnd.build(MINI, tmp_path, per_shard=PER_SHARD, spec=SPEC)
    assert whole.resumed == 10
    assert whole.cells + part.cells == sum(unit.cells for unit in bnd.units(MINI))

    again = bnd.build(MINI, tmp_path, per_shard=PER_SHARD, spec=SPEC)
    assert again.cells == 0 and again.resumed == whole.shards


def test_a_shard_built_against_another_tail_reads_as_not_done(tmp_path):
    """§6.7's refusal: a blend of two continuations is a plausible wrong answer, not a crash."""
    bnd.build(MINI, tmp_path, per_shard=PER_SHARD, spec=SPEC, limit=4)
    other = bnd.build(MINI, tmp_path, per_shard=PER_SHARD, spec=(SPEC[0], SPEC[1], SPEC[2] + 1),
                      limit=4)
    assert other.resumed == 0
    with pytest.raises(Exception):
        bnd.read(tmp_path, bnd.key_of(bnd.shards(bnd.units(MINI), PER_SHARD)[0]), MINI, spec=SPEC)


def test_workers_write_the_same_sweep_as_one_process(tmp_path):
    alone = tmp_path / 'alone'
    many = tmp_path / 'many'
    one = bnd.build(MINI, alone, per_shard=PER_SHARD, spec=SPEC, limit=6)
    pool = bnd.build(MINI, many, per_shard=PER_SHARD, spec=SPEC, limit=6, workers=3)
    assert one.cells == pool.cells

    for key in sorted(path.stem for path in alone.glob('shard*.npz')):
        here = bnd.read(alone, key, MINI, spec=SPEC)
        there = bnd.read(many, key, MINI, spec=SPEC)
        for name in bnd.PROVIDES:
            assert np.array_equal(getattr(here, name), getattr(there, name)), name


def test_the_ragged_ladder_keeps_every_entry_a_cell_can_read(swept):
    """`Boundary.at` reads `ladder[i][:pone[i] + 1]`, so that much has to survive the flattening."""
    got, root = swept
    key = sorted(path.stem for path in root.glob('shard*.npz'))[0]
    shard = bnd.read(root, key, MINI, spec=SPEC)
    for index in range(min(shard.cells, 200)):
        one = shard.at(index)
        assert one.ladder.shape[1] >= int(one.pone.max()) + 1
        assert float(one.weight.sum()) == pytest.approx(1.0)
