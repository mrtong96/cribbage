"""
The states, and the invariant they enforce (DESIGN.md §6.1).

§6.1 names three levels. Only two of them are types in this package:

    rules.hand.Hand  --SolverState.at_play()-->  SolverState  --.project(seat)-->  PlayerState
     (observer level)

**The observer level is `rules.hand.Hand`, not a type of its own.** An earlier draft had a separate
`ObserverState` holding both keeps, the crib and the starter -- which is exactly what `Hand` already
holds, and `log.HandRecord` beside it. Three types describing one hand is three implementations of
one thing, against §1's goal 3, and the redundancy was not even informational: the proposed observer
state held no card a `SolverState` could not already derive from `thrown`. So the level is kept as a
*statement about who may see what* and the type it names is the one that already existed.

What the two remaining types are for:

  * **`SolverState`** -- one decision point, as values. Everything a solver may legitimately see,
    including both seats' cards. Built per decision and lowered to arrays for a kernel.
  * **`PlayerState`** -- the subset one seat may legally see, projected out of a solver state and
    cut loose from it. What a policy is handed when it acts.

The narrowing happens once, at `project`, and that is the only place it happens.
"""
