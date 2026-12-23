#!/bin/zsh
# after the removal training, its one-deck grading and the four audits (audit-removal.sh):
# 1. W_blind for the removal EV model -- the walk's objective must be the opening model's own win
#    surface (runs/wblind-sample.py), and one deck changes the point distribution it is built on.
#    48 blocks of 8,000 = 384,000 hands, the size of wblind-standard-r08-pooled.
# 2. the board-aware walk, one deck, opened from standard-removal-r16 (round eight was only the
#    early read), into its own directory: field.finals refuses two walks in one, which would
#    break the GUI
cd /Users/mtong/src/cribbage
PY=/Users/mtong/miniconda3/bin/python; R=version_6/runs
until grep -q "^done in" $R/fit-removal.log; do sleep 300; done
BUSY="audit-removal.sh|grade-removal|tools/audit.py|tools/fit.py"
while pgrep -f "$BUSY" > /dev/null; do sleep 300; done
SURF=$R/wblind-standard-removal-r16.npz
if [[ ! -f $SURF ]]; then
  nice -n 10 $PY $R/guarded.py --log $R/wblind-removal.mem.log -- \
    $PY $R/wblind-sample.py $R/standard-removal-r16.npz --blocks 48 --each 8000 --workers 8 \
    --seed 7 --into $SURF --blocks-into $R/wblind-standard-removal-r16-blocks.npz \
    > $R/wblind-removal.log 2>&1 || exit 1
fi
nice -n 10 $PY $R/guarded.py --log $R/walk-removal.mem.log -- \
  $PY version_6/tools/board.py $R/standard-removal-r16.npz --surface $SURF --size standard \
  --deals 200000 --seed 5 --removal --tag=-removal --into $R/boards-removal \
  > $R/walk-removal.log 2>&1
