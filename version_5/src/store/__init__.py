"""
Artifacts, and the caching pattern (DESIGN.md §6.7).

`artifact` stores a generated constant with everything needed to *resume* from it rather than merely
read it. `checkpoint` is the same machinery per unit of work, so a killed run continues instead of
restarting.
"""
