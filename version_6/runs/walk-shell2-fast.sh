#!/bin/zsh
# Shell 2 on the faster code (parallel resolve, compiled discard kernels): 119-119 and 120-118 in
# two processes side by side (tools/board.py --boards; boards of one total never reach each other),
# each resuming from whatever rounds it already wrote, then one read-back pass over all three.
cd /Users/mtong/src/cribbage
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
ARGS=($R/standard-removal-r16.npz --surface $R/wblind-standard-removal-r16.npz --size standard
      --deals 200000 --seed 5 --removal --tag=-removal --into $R/boards-removal --from-shell 2 --shells 1)
for b in 119-119 120-118; do
  nice -n 10 $PY $R/guarded.py --log $R/walk-shell2-$b.mem.log -- \
    $PY version_6/tools/board.py $ARGS --boards $b > $R/walk-shell2-$b.log 2>&1 &
done
wait
echo "$(date) both boards done; reading shell 2 back"
nice -n 10 $PY $R/guarded.py --log $R/walk-shell2-final.mem.log -- \
  $PY version_6/tools/board.py $ARGS > $R/walk-shell2-final.log 2>&1
echo "$(date) read back"
