#!/bin/zsh
# Shell 2 split across two processes (tools/board.py --boards): the running walk (walk-shell2.sh,
# guard 48497) finishes 119-119 and is stopped there; this trains 120-118 beside it, since boards
# of one total never reach each other. When both are done, one read-back pass over all three
# boards prints the shell's readings and whether it is worth walking past.
cd /Users/mtong/src/cribbage
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
ARGS=($R/standard-removal-r16.npz --surface $R/wblind-standard-removal-r16.npz --size standard
      --deals 200000 --seed 5 --removal --tag=-removal --into $R/boards-removal --from-shell 2 --shells 1)
nice -n 10 $PY $R/guarded.py --log $R/walk-shell2-b.mem.log -- \
  $PY version_6/tools/board.py $ARGS --boards 120-118 > $R/walk-shell2-b.log 2>&1 &
side=$!
# the main walk's final 119-119 reading is a 'vs ev' line after round one; stop it there
until grep -qE "^ +119,119 +r0[2-9] vs ev" $R/walk-shell2.log; do
  kill -0 48497 2>/dev/null || break
  sleep 30
done
if kill -0 48497 2>/dev/null; then
  kids=$(pgrep -P 48499)
  kill -TERM 48497 48499 $kids 2>/dev/null; sleep 20; kill -KILL 48497 48499 $kids 2>/dev/null
  echo "$(date) 119-119 settled; main walk stopped"
fi
while kill -0 $side 2>/dev/null; do sleep 60; done
echo "$(date) 120-118 done; reading shell 2 back"
nice -n 10 $PY $R/guarded.py --log $R/walk-shell2-final.mem.log -- \
  $PY version_6/tools/board.py $ARGS > $R/walk-shell2-final.log 2>&1
echo "$(date) read back"
