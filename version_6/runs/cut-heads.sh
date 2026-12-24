#!/bin/zsh
# waits for the cut/tail audit to finish, then solves the blind control and the 13 per-cut heads
# one at a time (about 11 GiB each), then scores them exactly (runs/cut-heads.py)
cd /Users/mtong/src/cribbage
while kill -0 15515 2>/dev/null; do sleep 60; done
PY=/Users/mtong/miniconda3/bin/python
nice -n 10 $PY version_6/runs/guarded.py --floor 3 --log version_6/runs/cut-heads-solve.mem.log -- \
  $PY version_6/runs/cut-heads.py solve --ranks blind 0 1 2 3 4 5 6 7 8 9 10 11 12 \
  > version_6/runs/cut-heads-solve.log 2>&1 || exit 1
exec nice -n 10 $PY version_6/runs/guarded.py --floor 3 --log version_6/runs/cut-heads-eval.mem.log -- \
  $PY version_6/runs/cut-heads.py evaluate > version_6/runs/cut-heads-eval.log 2>&1
