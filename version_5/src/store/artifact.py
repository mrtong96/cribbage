"""
A generated constant, stored with what a later run needs to continue (DESIGN.md §6.7).

version_5 regenerates its own constants rather than copying version_4's (§1.1), so the caching
pattern is a first-class concern: generate once, store, reuse, keep the generator alongside.

**The two failures this is shaped by are version_4's, and each gets a mechanism rather than a
convention.**

*A strategy keyed on node index is silently wrong against a renumbered tree* -- it answers every
lookup with another position's move. So an artifact records the **digest of whatever it is keyed
against**, and `load` refuses a mismatch. The refusal is the whole point: the failure being prevented
is not a crash, it is a plausible wrong answer, so nothing downstream would report it.

*A shelf of policies stored without their values could not be resumed from at all*, because the
boards below would read their successors out of a stale surface with nothing noticing. So an artifact
declares what it **provides**, and a caller declares what it **requires**; loading something that
cannot be resumed from fails at the load rather than thousands of boards later.

**Writes are atomic.** A run killed mid-write must not leave a file that loads as a short artifact --
that is the same silent-wrong-answer shape again. The bytes go to a temporary name and are renamed
into place, which is atomic on every filesystem this runs on, so a reader sees the old file or the
new one and never a partial one.
"""
from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import os
import pathlib
import time

import numpy as np

#: bumped when the on-disk layout changes in a way older readers cannot handle
FORMAT = 1

#: where generated constants live (§14.1). A default, not a policy: every writer here takes a path,
#: and a caller with its own root -- a test, a second sweep, a scratch run -- passes one instead.
RESOURCES = pathlib.Path(__file__).resolve().parents[2] / 'resources'

_META = '__meta__'


class StaleArtifact(Exception):
    """The artifact was built against something that has since changed."""


class IncompleteArtifact(Exception):
    """The artifact loads, but does not carry what the caller needs to continue."""


def digest_of(*parts) -> str:
    """
    A stable hex digest over anything an artifact might be keyed against.

    Stable **across runs and processes**, which rules out `hash()` -- Python salts string hashing per
    process, so an artifact keyed on it would refuse to load in the run after the one that wrote it.
    Structures are canonicalised before hashing so that two equal values digest equally regardless of
    dict ordering.

    Arrays are hashed by their bytes together with shape and dtype, because a tree stored as an array
    is exactly the thing §6.7 says must be digested -- and two arrays with the same bytes and
    different shapes are different trees.
    """
    return hashlib.sha256(_canonical(parts).encode()).hexdigest()


def _canonical(value) -> str:
    """A value as a string that depends on everything about it and nothing about this process."""
    if isinstance(value, np.ndarray):
        body = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return f'array({value.shape},{value.dtype},{body})'
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, enum.Enum):
        return f'enum({type(value).__name__}.{value.name})'
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: _canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return f'{type(value).__name__}({json.dumps(fields, sort_keys=True)})'
    if isinstance(value, dict):
        return json.dumps({_canonical(k): _canonical(v) for k, v in value.items()}, sort_keys=True)
    if isinstance(value, (set, frozenset)):
        return json.dumps(sorted(_canonical(v) for v in value))
    if isinstance(value, (list, tuple)):
        return json.dumps([_canonical(v) for v in value])
    if isinstance(value, (str, int, float, bool, type(None))):
        return json.dumps(value)
    raise TypeError(f'{type(value).__name__} has no canonical form, so it cannot be digested')


@dataclasses.dataclass(frozen=True, slots=True)
class Artifact:
    """What was stored, and everything about how it came to be."""

    arrays: dict[str, np.ndarray]
    #: what produced it -- a generator name, and whatever else identifies the run (§6.7)
    provenance: dict
    #: the digest of what it is keyed against
    keyed_to: str

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    @property
    def provides(self) -> tuple[str, ...]:
        return tuple(sorted(self.arrays))


def save(path, arrays: dict[str, np.ndarray], *, generator: str, keyed_to: str,
         seed: int | None = None, samples: int | None = None, extra: dict | None = None,
         compress: bool = False) -> Artifact:
    """
    Write an artifact, atomically.

    Args:
        generator: what produced this. §6.7 asks for the generator to be kept alongside, because an
            artifact nobody can regenerate is a constant nobody can check.
        keyed_to: `digest_of(...)` over whatever this is indexed against. A later `load` that passes
            a different digest is refused.
        seed, samples: what a re-run needs to reproduce it bit-identically (§6.7's determinism note).
        compress: deflate the members. **Per artifact and off by default**, because the trade runs
            opposite ways across this project's two kinds of artifact. A leaf cache or a boundary
            shard is read on the critical path of every round and holds dense float, where deflate
            costs seconds to save almost nothing. A board's round file is written once per forty
            minutes and is mostly a strategy table that is 80% zeros: 91.4 MB becomes 17.5 MB for
            1.7 s. `load` reads either, so this changes no reader.
    """
    path = pathlib.Path(path)
    if not arrays:
        raise ValueError('an artifact with no arrays carries nothing to resume from')
    for name in arrays:
        if name == _META:
            raise ValueError(f'{_META} is reserved for the artifact metadata')

    meta = {
        'format': FORMAT,
        'generator': generator,
        'keyed_to': keyed_to,
        'seed': seed,
        'samples': samples,
        'provides': sorted(arrays),
        'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
        **(extra or {}),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    # A distinct temporary per process, so two runs writing the same artifact cannot interleave.
    # It ends in `.npz` so that numpy does not append its own suffix, and numpy is given the *path*
    # rather than an open handle so that it owns the zip's lifetime: handed a handle, a failure
    # part-way leaves numpy's ZipFile alive over a file this function has already closed, and its
    # finaliser then raises at collection time -- noise in the middle of a multi-day sweep.
    # The leading dot marks this as not-a-unit to a `Checkpoint` scanning the same directory. Note
    # it is only a marker: `pathlib.Path.glob` matches leading dots, unlike shell globbing, so the
    # protection is `checkpoint.SAFE_KEY` refusing a name that starts with one. Both halves are
    # needed -- §8.6 runs workers in parallel, and a scan that mistook an in-flight staging file for
    # a unit would have `sweep_unusable` delete another worker's write.
    staging = path.with_name(f'.{path.name}.{os.getpid()}.writing.npz')
    try:
        write = np.savez_compressed if compress else np.savez
        write(str(staging), **arrays, **{_META: np.array(json.dumps(meta))})
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    return Artifact(dict(arrays), meta, keyed_to)


def load(path, *, keyed_to: str | None = None, requires: tuple[str, ...] = ()) -> Artifact:
    """
    Read an artifact, refusing one that cannot be trusted or cannot be resumed from.

    Args:
        keyed_to: if given, the digest this must have been built against. A mismatch raises
            `StaleArtifact` rather than returning data that would answer every lookup wrongly.
        requires: array names a caller needs in order to continue. Missing ones raise
            `IncompleteArtifact` -- version_4's shelf-without-values, caught at the load.
    """
    path = pathlib.Path(path)
    with np.load(path, allow_pickle=False) as handle:
        if _META not in handle.files:
            raise IncompleteArtifact(f'{path} carries no metadata, so it cannot be checked')
        meta = json.loads(str(handle[_META]))
        arrays = {name: handle[name] for name in handle.files if name != _META}

    if meta.get('format') != FORMAT:
        raise StaleArtifact(
            f'{path} is format {meta.get("format")} and this reader is format {FORMAT}')
    if keyed_to is not None and meta.get('keyed_to') != keyed_to:
        raise StaleArtifact(
            f'{path} was built against {meta.get("keyed_to", "?")[:12]} and is being read against '
            f'{keyed_to[:12]}. Regenerate it: reading it would answer every lookup with another '
            f'key\'s value, which nothing downstream would report.')

    missing = [name for name in requires if name not in arrays]
    if missing:
        raise IncompleteArtifact(
            f'{path} does not carry {missing}, so a run cannot continue from it -- it was written '
            f'with {sorted(arrays)}')
    return Artifact(arrays, meta, meta.get('keyed_to', ''))


def cached(path, build, *, generator: str, keyed_to: str, requires: tuple[str, ...] = (),
           seed: int | None = None, samples: int | None = None,
           extra: dict | None = None, rebuild: bool = False) -> Artifact:
    """
    Load the artifact at `path`, or build and store it. §6.7's pattern in one call.

    A stale or unusable artifact is **rebuilt rather than raised on**, which is the difference
    between this and `load`: a caller reaching for `cached` is saying it can regenerate, so the right
    answer to a changed digest is to regenerate. A caller that cannot should use `load` and get the
    refusal.

    `build` takes no arguments and returns `{name: array}`.
    """
    path = pathlib.Path(path)
    if not rebuild and path.exists():
        try:
            return load(path, keyed_to=keyed_to, requires=requires)
        except (StaleArtifact, IncompleteArtifact, ValueError, OSError):
            pass                    # regenerate below; the reason is in the exception we discard
    return save(path, build(), generator=generator, keyed_to=keyed_to,
                seed=seed, samples=samples, extra=extra)
