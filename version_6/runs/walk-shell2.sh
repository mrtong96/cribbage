#!/bin/zsh
# Shell 2 of the removal walk (total 238: 118-120, 119-119, 120-118), after the queued re-solve
# runs free the cores. Shells 0 and 1 load from disk as the field. Every duel -- each round's gain
# and the final read against the EV model -- now plays the tail on the posterior (REACH), which
# shells 0 and 1 were read without (runs/shell-reach.py). --shells 1 stops after this shell.
cd /Users/mtong/src/cribbage
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
while kill -0 41560 2>/dev/null || pgrep -f "runs/resolve-lattice.py|runs/shell-reach.py" > /dev/null; do
  sleep 120
done
nice -n 10 $PY $R/guarded.py --log $R/walk-shell2.mem.log -- \
  $PY version_6/tools/board.py $R/standard-removal-r16.npz --surface $R/wblind-standard-removal-r16.npz \
  --size standard --deals 200000 --seed 5 --removal --tag=-removal --into $R/boards-removal \
  --from-shell 2 --shells 1 > $R/walk-shell2.log 2>&1 &
walk=$!
caffeinate -i -s -w $walk
