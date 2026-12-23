# resources

Generated constants and cached passes, with their provenance (DESIGN.md §6.7, §14.1).

Nothing here is written by hand and nothing here is required: every file is rebuilt by its own
generator if it is missing, and refused rather than trusted if it was built against something that
has since changed. Deleting a cached pass costs time and nothing else.

**`boards/` is the exception and is worth backing up.** A solved board is around forty minutes a
round and a dozen rounds deep, so rebuilding one is hours rather than the seconds the other
artifacts cost. It is under `resources` because it is generated and carries its own provenance, not
because it is cheap.

Each artifact is a `.npz` carrying a `__meta__` member with the generator that produced it, the
digest it is keyed against, and the seed and sample count a re-run needs to reproduce it. See
`src/store/artifact.py`; `artifact.RESOURCES` points here.

| what | written by | keyed against |
| --- | --- | --- |
| `head-leaves-*.npz` | `model.head.Head._value_leaves` | the size, the window's depth, the board, the tail's training spec, the lattice, and the head's own float width |
| `boards/p_{pone}_d_{dealer}/round####.npz` | `model.loop.at_board` | the size, the board, the tail's spec, the head's iteration count, the lattice, the hand sample and the damping schedule |

A cached leaf pass is per board and per surface state, so it is large and short-lived: 0.57 MB at
the mini size and about 1.23 GB at the standard one, against the 0.71 h §6.8 measures the pass
costing there. It is worth keeping for the rounds of one board's solve, not for the sweep.

A board's rounds are the belief joint and both seats' throws -- the loop's whole state, so a run
resumes at the first round it has not finished rather than restarting. The position is in the path
as well as in the digest: the digest is what refuses a stale unit, the path is what lets a later
sweep find a board already solved. `model.loop.board_root` builds it.
