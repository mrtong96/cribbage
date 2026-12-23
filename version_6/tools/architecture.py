"""
DESIGN.md §4.5's rules, as checks rather than as prose.

**Why this exists at all.** version_5 enforced exactly one of its layering rules in a linter --
`oracle/` imports nothing from `model/` -- and that one held for the whole project. The half of its
table left to intention drifted far enough that two packages named in it were never built, their
contents landed in `model/`, and `model/` reached 47% of the source. A rule nobody checks is a
comment.

This lives outside `src/` deliberately: a linter that checks the layers must not be one of them.
"""
import ast
import collections
import pathlib

#: §4.5's table, as the edges each package may import **directly**. The allowance is transitive --
#: a package may reach anything its allowances can reach -- because the table reads "each may import
#: the ones above it and nothing below".
TABLE = {
    'jit': frozenset(),
    'rules': frozenset({'jit'}),
    'state': frozenset({'rules'}),
    'game': frozenset({'rules', 'state'}),
    'oracle': frozenset({'rules', 'game', 'jit'}),
    'store': frozenset({'rules'}),
    'model': frozenset({'jit', 'rules', 'state', 'store'}),
    'bot': frozenset({'model', 'store', 'state'}),
    'ladder': frozenset({'bot', 'game'}),
    'trainer': frozenset({'bot', 'game'}),
    'gui': frozenset({'trainer', 'ladder', 'game'}),
}

#: what a package may not import **directly**, whatever the transitive closure allows. These are the
#: rules whose point is the direct dependency: a `gui` that reaches a rule through `game` is fine,
#: and one that names `rules` itself is version_3's architectural failure returning.
DIRECT_BANS = {
    'gui': frozenset({'rules', 'jit'}),
    'bot': frozenset({'state.solver'}),
}

#: §4.5 rule 3, named separately because it is the one version_5 kept and the one that held
NEVER_FROM_ORACLE = frozenset({'model', 'bot'})

#: packages the table claims that are not built yet, with the milestone that builds them. Listed so
#: a row nobody ever builds cannot hide, which is exactly what happened to version_5's `sweep/`
PENDING = {}

#: modules that exist as stubs, with the milestone that fills them. **A package of stubs passes the
#: empty-package check**, because it has files -- so without this, `game/` could sit unimplemented
#: and unclaimed exactly as version_5's `sweep/` did, one level further down
UNBUILT = {}

#: §4.5 rule 7 is waived for `oracle/`, which cannot import the model and so must restate what it
#: checks. The exemption stops there: no other package may claim it
EXEMPT_FROM_DUPLICATION = frozenset({'oracle'})

#: one name in two modules of a package, allowed with its reason. An entry here is a decision taken
#: rather than a collision nobody noticed
ALLOWED_COLLISIONS = {
    ('jit', 'scratch_of'): 'a per-module convention for "the working space my kernels need"',
    ('gui', 'main'): 'each renderer is its own entry point, run with `python -m`',
}


def _closure(package: str) -> frozenset:
    """Everything `package` may reach, following the table transitively."""
    seen, pending = set(), [package]
    while pending:
        for one in TABLE.get(pending.pop(), ()):
            if one not in seen:
                seen.add(one)
                pending.append(one)
    return frozenset(seen)


def imports_of(source: pathlib.Path) -> set:
    """
    Every `version_6.src.*` this file imports, as `package` and as `package.module`.

    Both granularities, because rule 1 is about packages and rule 4 is about one module inside one.
    """
    got = set()
    for node in ast.walk(ast.parse(source.read_text(encoding='utf-8'))):
        parts = None
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split('.')
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bits = alias.name.split('.')
                if bits[:2] == ['version_6', 'src'] and len(bits) > 2:
                    got.add(bits[2])
                    if len(bits) > 3:
                        got.add(f'{bits[2]}.{bits[3]}')
            continue
        if parts and parts[:2] == ['version_6', 'src'] and len(parts) > 2:
            got.add(parts[2])
            if len(parts) > 3:
                got.add(f'{parts[2]}.{parts[3]}')
    return got


def _sources(root: pathlib.Path):
    """Every module of every package, as `(package, path)`."""
    for package in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('_')):
        for source in sorted(package.rglob('*.py')):
            if source.name != '__init__.py':
                yield package.name, source


def check_imports(root: pathlib.Path) -> list:
    """Rule 1, and rules 2 and 3 as the cases of it that have their own names."""
    out = []
    for package, source in _sources(root):
        allowed = _closure(package) | {package}
        #: by package rather than by import line, so one offending line is one finding. The
        #: `package.module` granularity `imports_of` also returns is what rule 4 needs, not this
        for head in sorted({one.split('.')[0] for one in imports_of(source)}):
            if head not in allowed:
                rule = 2 if package == 'jit' else (3 if head in NEVER_FROM_ORACLE else 1)
                out.append((rule, f'{source.relative_to(root)} imports {head}'))
    return out


def check_direct_bans(root: pathlib.Path) -> list:
    """Rules 4 and 5: what a package may not name directly, whatever it may reach."""
    out = []
    for package, source in _sources(root):
        banned = DIRECT_BANS.get(package, frozenset())
        for one in imports_of(source) & banned:
            out.append((4 if package == 'bot' else 5,
                        f'{source.relative_to(root)} imports {one} directly'))
    return out


def check_packages(root: pathlib.Path) -> list:
    """Rule 6: a package on disk is in the table and holds something; a claimed one is accounted."""
    out = []
    on_disk = {p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('_')}
    for name in sorted(on_disk - set(TABLE)):
        out.append((6, f'{name}/ exists and is in no layer'))
    for name in sorted(on_disk):
        if name in TABLE and not [s for s in (root / name).rglob('*.py')
                                  if s.name != '__init__.py']:
            out.append((6, f'{name}/ is claimed by the table and is empty'))
    for name in sorted(set(TABLE) - on_disk - set(PENDING)):
        out.append((6, f'{name}/ is claimed by the table, is not built, and is not pending'))
    return out


def _is_stub(node) -> bool:
    """Whether this statement is `raise NotImplementedError`, in either of its two spellings."""
    if not isinstance(node, ast.Raise) or node.exc is None:
        return False
    what = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
    return isinstance(what, ast.Name) and what.id == 'NotImplementedError'


def check_unbuilt(root: pathlib.Path) -> list:
    """
    Rule 6, second half: a module that is still stubs is accounted for by a milestone.

    **Read from the syntax tree rather than from the text**, which matters more than it sounds.
    A search for the word fires on a docstring that *explains* the convention, so the text form
    punished writing about the rule and marked `bot/serving.py` unbuilt for describing why its two
    halves are abstract instead. An abstract method declares the same contract and raises nothing,
    which is why that module is not a stub under either reading.
    """
    out = []
    found = set()
    for package, source in _sources(root):
        tree = ast.parse(source.read_text(encoding='utf-8'))
        if any(_is_stub(node) for node in ast.walk(tree)):
            found.add(f'{package}/{source.stem}')
    for name in sorted(found - set(UNBUILT)):
        out.append((6, f'{name}.py is unimplemented and no milestone claims it'))
    for name in sorted(set(UNBUILT) - found):
        out.append((6, f'{name}.py is claimed as unbuilt by {UNBUILT[name]} and is implemented'))
    return out


def check_duplication(root: pathlib.Path) -> list:
    """Rule 7: one public name defined in two modules of one package."""
    out = []
    for package in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('_')):
        if package.name in EXEMPT_FROM_DUPLICATION:
            continue
        where = collections.defaultdict(list)
        for source in sorted(package.rglob('*.py')):
            if source.name == '__init__.py':
                continue
            for node in ast.parse(source.read_text(encoding='utf-8')).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    if not node.name.startswith('_'):
                        where[node.name].append(source.stem)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        for name in (target.elts if isinstance(target, ast.Tuple) else [target]):
                            if isinstance(name, ast.Name) and name.id.isupper():
                                where[name.id].append(source.stem)
        for name, modules in sorted(where.items()):
            if len(set(modules)) > 1 and (package.name, name) not in ALLOWED_COLLISIONS:
                out.append((7, f'{package.name}/: {name} is defined in {sorted(set(modules))}'))
    return out


def audit(root: pathlib.Path) -> list:
    """Every violation, as `(rule, what)`, lowest rule first."""
    return sorted(check_imports(root) + check_direct_bans(root) + check_packages(root)
                  + check_unbuilt(root) + check_duplication(root))


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1] / 'src'
    found = audit(root)
    for rule, what in found:
        print(f'  rule {rule}: {what}')
    if PENDING:
        print(f'  pending: {", ".join(f"{k}/ at {v}" for k, v in sorted(PENDING.items()))}')
    if UNBUILT:
        print(f'  unbuilt: {", ".join(f"{k}.py at {v}" for k, v in sorted(UNBUILT.items()))}')
    print(f'{len(found)} violation(s)')
    return 1 if found else 0


if __name__ == '__main__':
    raise SystemExit(main())
