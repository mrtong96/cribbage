"""
A generated constant, stored with what a later run needs to continue (DESIGN.md §6.7).

version_6 regenerates its own constants rather than copying version_5's, so the caching pattern is a
first-class concern: generate once, store, reuse, keep the generator alongside.

**Two failures, each given a mechanism rather than a convention.**

*A table keyed on positions is silently wrong against a renumbered enumeration* -- it answers every
lookup with another position's answer. So an artifact records the **digest of whatever it is keyed
to** and refuses to load against a different one, rather than trusting a filename.

*A killed run that cannot say what it finished has to start over.* So an artifact records what it
**provides**, and a load missing a required array raises rather than returning a partial answer that
reads as complete.

**The digest is stable across runs and machines**, which rules out `hash` -- randomized per process
for strings -- and anything that depends on dict ordering or on the address in a `repr`. A digest
that changes between runs turns the cache off and nobody notices except the clock.
"""
import hashlib
import json
import os
import pathlib

import numpy as np

FORMAT = 1

#: where generated constants live when a caller names no root
RESOURCES = pathlib.Path(__file__).resolve().parents[2] / 'resources'

#: the reserved key an artifact's own bookkeeping is stored under
_META = '__meta__'


class StaleArtifact(Exception):
    """Raised where a stored artifact was keyed to inputs that no longer hold."""


class IncompleteArtifact(Exception):
    """Raised where a stored artifact is missing something the caller required."""


def _canonical(part) -> bytes:
    """
    One value as bytes, the same way every time and on every machine.

    Arrays go in by dtype, shape and contents rather than by `repr`, which truncates. Mappings go in
    by sorted key. Anything else goes in by `repr`, which is why nothing with an address in its
    `repr` may be used as a key.
    """
    if isinstance(part, np.ndarray):
        return b'|'.join((b'array', str(part.dtype).encode(), str(part.shape).encode(),
                          np.ascontiguousarray(part).tobytes()))
    if isinstance(part, (bytes, bytearray)):
        return b'bytes|' + bytes(part)
    if isinstance(part, str):
        return b'str|' + part.encode()
    if isinstance(part, bool) or part is None:
        return f'const|{part}'.encode()
    if isinstance(part, (int, float)):
        return f'number|{part!r}'.encode()
    if isinstance(part, dict):
        return b'dict|' + b'|'.join(_canonical(k) + b'=' + _canonical(part[k])
                                    for k in sorted(part, key=repr))
    if isinstance(part, (list, tuple)):
        return b'seq|' + b'|'.join(_canonical(one) for one in part)
    if '0x' in repr(part):
        raise ValueError(f'{part!r} has an address in its repr and cannot key an artifact')
    return b'repr|' + repr(part).encode()


def digest_of(*parts) -> str:
    """A stable digest of whatever an artifact is keyed to."""
    got = hashlib.sha256()
    for part in parts:
        got.update(_canonical(part))
        got.update(b'\x00')
    return got.hexdigest()


class Artifact:
    """What was loaded: its arrays, and what it says about itself."""

    __slots__ = ('arrays', 'meta')

    def __init__(self, arrays: dict, meta: dict):
        self.arrays = arrays
        self.meta = meta

    @property
    def generator(self) -> str:
        """What made it."""
        return self.meta.get('generator', '')

    @property
    def keyed_to(self) -> str:
        """The digest of the inputs it was made from."""
        return self.meta.get('keyed_to', '')

    def provides(self, *names) -> bool:
        """Whether every one of `names` is present."""
        return all(name in self.arrays for name in names)

    def __repr__(self) -> str:
        return (f'<Artifact by {self.generator} keyed to {self.keyed_to[:12]}, '
                f'{len(self.arrays)} array(s)>')


def save(path, arrays: dict, generator: str, keyed_to: str, provides=()) -> pathlib.Path:
    """
    Write arrays with the digest and the generator that made them.

    **Written atomically** -- to a temporary beside the target, then renamed -- so a kill leaves
    either the old file or the new one and never a half-written one that loads. A checkpoint is
    written per unit of work precisely so a kill costs at most the unit in flight, and that is worth
    nothing if the write itself can be interrupted halfway.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = [name for name in provides if name not in arrays]
    if missing:
        raise IncompleteArtifact(f'{path.name} promises {missing} and does not hold them')
    meta = {'format': FORMAT, 'generator': generator, 'keyed_to': keyed_to,
            'provides': list(provides) or sorted(arrays)}
    #: named `.npz` so `savez_compressed` does not append the suffix itself and leave the rename
    #: pointing at a file that is not there
    staged = path.with_name(f'{path.name}.{os.getpid()}.staged.npz')
    np.savez_compressed(staged, **arrays, **{_META: np.array(json.dumps(meta))})
    os.replace(staged, path)
    return path


def load(path, generator: str = None, keyed_to: str = None, requires=()) -> Artifact:
    """Read arrays back, refusing a changed digest or a missing requirement."""
    path = pathlib.Path(path)
    with np.load(path, allow_pickle=False) as got:
        meta = json.loads(str(got[_META])) if _META in got.files else {}
        arrays = {name: got[name] for name in got.files if name != _META}
    artifact = Artifact(arrays, meta)
    if meta.get('format') != FORMAT:
        raise StaleArtifact(f'{path.name} is format {meta.get("format")}, this reads {FORMAT}')
    if generator is not None and artifact.generator != generator:
        raise StaleArtifact(f'{path.name} was made by {artifact.generator!r}, not {generator!r}')
    if keyed_to is not None and artifact.keyed_to != keyed_to:
        raise StaleArtifact(f'{path.name} is keyed to {artifact.keyed_to[:12]}, '
                            f'not {keyed_to[:12]}')
    missing = [name for name in requires if name not in arrays]
    if missing:
        raise IncompleteArtifact(f'{path.name} is missing {missing}')
    return artifact


def cached(path, made, generator: str, keyed_to: str, requires=(), rebuild: bool = False):
    """
    Load `path` if it is current, otherwise call `made()`, store the result and return it.

    A stale or incomplete artifact is **rebuilt rather than raised on**, because that is what a
    cache is for; a corrupt one is not caught, because a file that cannot be read is a different
    problem and hiding it would make the cache a place bugs go to be forgotten.
    """
    path = pathlib.Path(path)
    if not rebuild and path.exists():
        try:
            return load(path, generator=generator, keyed_to=keyed_to, requires=requires)
        except (StaleArtifact, IncompleteArtifact):
            pass
    arrays = made()
    save(path, arrays, generator=generator, keyed_to=keyed_to, provides=tuple(requires))
    return Artifact(dict(arrays), {'format': FORMAT, 'generator': generator,
                                   'keyed_to': keyed_to, 'provides': sorted(arrays)})
