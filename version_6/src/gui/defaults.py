"""
What the renderers and the baseline open when nothing is named: one place, so they cannot drift.

`app`, `terminal` and `profile baseline` each take `--model` and `--boards`. A baseline is keyed
by the field's name (`profile.read_baseline`), so a GUI defaulting to one model while the baseline
tool defaults to another would leave every profile uncalibrated without saying why.
"""
import pathlib

#: where a run's artifacts live, and the profiles beside them
RUNS = pathlib.Path(__file__).resolve().parents[2] / 'runs'

#: the EV model, which answers wherever no board model does. Round sixteen of the one-deck (card
#: removal) alternation: round eight duelled +3.1 +/- 0.8 Elo over two-deck round sixteen, and in
#: the one-deck game round sixteen is exploitable by 0.044 a hand against two-deck r16's 0.156,
#: at round eight's 0.044 but nearer the equilibrium value (DESIGN.md §4.6b)
MODEL = RUNS / 'standard-removal-r16.npz'

#: a walk's board models and objective, read from disk as hands need them
BOARDS = RUNS / 'boards'
