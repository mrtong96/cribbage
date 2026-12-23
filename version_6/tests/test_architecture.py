"""
DESIGN.md §4.5's seven rules, enforced (M2).

Each rule gets its own test, so a failure names the rule rather than reporting "the architecture is
wrong". The negative tests matter as much as the positive ones: a linter that passes because it
checks nothing is the failure mode here, so each check is also shown rejecting something.
"""
import pathlib

import pytest

from version_6.tools import architecture as arch

ROOT = pathlib.Path(__file__).resolve().parents[1] / 'src'


def by_rule(found, rule):
    return [what for number, what in found if number == rule]


@pytest.fixture(scope='module')
def found():
    return arch.audit(ROOT)


def test_the_tree_is_clean(found):
    assert found == [], 'every violation should be fixed, not allowlisted'


def test_rule_1_imports_follow_the_table(found):
    assert by_rule(found, 1) == []


def test_rule_2_jit_imports_nothing_outside_itself(found):
    """
    The strictest rule, and the one writing the skeleton broke five times.

    `size: Size` is the natural annotation to type and it makes the bottom layer depend on a layer
    above it. The kernels take a size by duck typing instead.
    """
    assert by_rule(found, 2) == []
    assert arch._closure('jit') == frozenset(), 'jit may reach nothing'


def test_rule_3_the_oracle_cannot_reach_the_model(found):
    assert by_rule(found, 3) == []
    reach = arch._closure('oracle')
    assert not (reach & arch.NEVER_FROM_ORACLE), 'not even transitively'
    assert 'jit' in reach, 'the independence is from the model, not from the rules'


def test_rule_4_a_bot_cannot_name_a_solver_state(found):
    """§6.1's invariant as a property of the import graph rather than one a reviewer checks."""
    assert by_rule(found, 4) == []
    assert 'state.solver' in arch.DIRECT_BANS['bot']
    assert 'state' in arch._closure('bot'), 'it still reaches the package, for `state.player`'


def test_rule_5_the_view_layer_names_no_rule(found):
    assert by_rule(found, 5) == []
    assert arch.DIRECT_BANS['gui'] == frozenset({'rules', 'jit'})


def test_rule_6_every_package_is_claimed_built_or_pending(found):
    assert by_rule(found, 6) == []
    on_disk = {p.name for p in ROOT.iterdir() if p.is_dir() and not p.name.startswith('_')}
    assert on_disk | set(arch.PENDING) == set(arch.TABLE), \
        'the table, what exists, and what is pending must account for each other exactly'


def test_rule_6_names_the_milestone_that_builds_each_pending_package():
    """
    A row nobody ever builds is what happened to version_5's `sweep/` and `bot/`.

    Pinning the set here means both halves fail loudly: adding a row without planning to build it,
    and building one without striking it off.

    **What pinning cannot do is check the milestone**, because this line restates it rather than
    deriving it. `bot` read `M12` from before the ladder moved to M13 and this test asserted the
    stale value for as long as it stood -- a second copy of the label, not a guard on it. The
    membership is the claim; the value beside it is only as good as the edit that set it.
    """
    assert arch.PENDING == {}


def test_rule_7_no_name_means_two_things_in_one_package(found):
    assert by_rule(found, 7) == []


def test_rule_7_is_waived_only_for_the_oracle():
    """It must restate what it checks, because rule 3 forbids it from importing the model."""
    assert arch.EXEMPT_FROM_DUPLICATION == frozenset({'oracle'})


def test_an_allowed_collision_carries_its_reason():
    for key, why in arch.ALLOWED_COLLISIONS.items():
        assert isinstance(why, str) and len(why) > 20, f'{key} is allowed without saying why'


def test_the_linter_rejects_a_layering_violation(tmp_path):
    """A check that cannot fail is not a check."""
    (tmp_path / 'jit').mkdir()
    (tmp_path / 'jit' / 'bad.py').write_text('from version_6.src.rules.size import Size\n')
    (tmp_path / 'rules').mkdir()
    (tmp_path / 'rules' / 'size.py').write_text('Size = object\n')
    got = arch.check_imports(tmp_path)
    assert [rule for rule, _ in got] == [2], 'jit reaching rules is rule 2'


def test_the_linter_rejects_a_duplicate_name(tmp_path):
    (tmp_path / 'rules').mkdir()
    (tmp_path / 'rules' / 'one.py').write_text('def shared():\n    pass\n')
    (tmp_path / 'rules' / 'two.py').write_text('def shared():\n    pass\n')
    got = arch.check_duplication(tmp_path)
    assert len(got) == 1 and 'shared' in got[0][1]


def test_the_linter_rejects_an_empty_claimed_package(tmp_path):
    (tmp_path / 'rules').mkdir()
    (tmp_path / 'rules' / '__init__.py').write_text('')
    got = arch.check_packages(tmp_path)
    assert any('is claimed by the table and is empty' in what for _, what in got)


def test_the_linter_rejects_a_package_in_no_layer(tmp_path):
    (tmp_path / 'invented').mkdir()
    (tmp_path / 'invented' / 'thing.py').write_text('')
    got = arch.check_packages(tmp_path)
    assert any('is in no layer' in what for _, what in got)


def test_rule_6_accounts_for_every_unimplemented_module(found):
    """
    A package of stubs passes the empty-package check, because it has files.

    Without this, `game/` could sit unimplemented and unclaimed exactly as version_5's `sweep/` did,
    one level further down -- in the layer table, present on disk, and never filled.

    **The check runs in both directions**, which is what makes the pin below maintenance rather
    than decoration: filling a stub fails rule 6 until the entry is removed, so the list shrinks by
    a deliberate edit as M13 lands instead of quietly describing a module that is finished.
    """
    assert by_rule(found, 6) == []
    assert arch.UNBUILT == {}, 'M13 filled the last of them'


def test_the_linter_rejects_an_unclaimed_stub(tmp_path):
    (tmp_path / 'rules').mkdir()
    (tmp_path / 'rules' / 'invented.py').write_text(
        'def thing():\n    raise NotImplementedError\n')
    got = arch.check_unbuilt(tmp_path)
    assert any('no milestone claims it' in what for _, what in got)


def test_the_linter_notices_a_claimed_stub_that_got_built(tmp_path, monkeypatch):
    """
    Both halves fail: an unclaimed stub, and a claim nobody struck off after building it.

    **The claim is made here rather than borrowed from the shipped one.** Reading the real
    `UNBUILT` made this pass for whatever happened to be unbuilt that week, and the tree it writes
    below was never consulted -- so it went green when M13 emptied the list and the branch it
    names stopped running. A check against a module that exists only in `tmp_path` cannot do that.
    """
    (tmp_path / 'jit').mkdir()
    (tmp_path / 'jit' / 'invented.py').write_text('def thing():\n    return 1\n')
    monkeypatch.setattr(arch, 'UNBUILT', {'jit/invented': 'M0'})
    got = arch.check_unbuilt(tmp_path)
    assert any('is implemented' in what for _, what in got)
