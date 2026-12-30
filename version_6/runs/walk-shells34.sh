#!/bin/zsh
# Shells 3 and 4 of the removal walk (totals 237 and 236: 4 and 5 boards), after shell 2's serial
# walk (pid 20731) exits. One process, a board at a time, 8 sweep workers, numba capped at 8
# (jit/threads.py). The walk's own rule still applies: if no seat at any board of shell 3 takes
# 0.005 over the EV model, it stops there rather than training shell 4.
cd /Users/mtong/src/cribbage
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
while kill -0 20731 2>/dev/null; do sleep 120; done
nice -n 10 $PY $R/guarded.py --log $R/walk-shells34.mem.log -- \
  $PY version_6/tools/board.py $R/standard-removal-r16.npz --surface $R/wblind-standard-removal-r16.npz \
  --size standard --deals 200000 --seed 5 --removal --tag=-removal --into $R/boards-removal \
  --from-shell 3 --shells 2 --workers 8 > $R/walk-shells34.log 2>&1 &
walk=$!
caffeinate -i -s -w $walk
