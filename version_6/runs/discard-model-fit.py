"""
The discard pilot's models (DESIGN.md §4.6b): fit the board models' discards from board-free
features (`discard-model-data.py`), and price "model plus exceptions" against a table of decisions.

Two scorers, each picking the highest-scoring of a hand's 15 splits:

  * `trees`: sklearn's histogram gradient boosting, a split's row labelled 1 where the board chose
    it, its predicted probability the score;
  * `net`: a small network scoring all 15 together, trained by cross-entropy so the board's choice
    wins (listwise), on standardised features.

**A compressor is fitted to exactly what it stores**, so the number that matters is the fit on the
hands it was given. But the thing to store is a decision for every distinct six-card hand, and the
sample is 0.5% of that table: the hands left out of the fit stand for the rest of it, and their
exception rate is what a compressed full table would carry. Both are reported, over a sweep of
model sizes; the two meet where the model is small beside the data.

A decision table stores one of 15 splits per distinct six-card hand: log2(15) = 3.91 bits a hand.
Exceptions to a model are priced two ways per hand: a flag plus the split where flagged
(1 + 4 o bits), and the entropy bound H(o) + o log2(14). The model's own bytes are spread over the
distinct hands (suit-symmetric six-card hands, counted exactly) of one board and one seat.

    python version_6/runs/discard-model-fit.py > version_6/runs/discard-model-fit.log
"""
import itertools
import math
import pathlib
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

RUNS = pathlib.Path(__file__).resolve().parent
DATA = RUNS / 'discard-model'
FLOOR = 1e-4
TRAIN = 0.8


def distinct_hands(deck=52, ranks=13, suits=4, take=6) -> int:
    """Six-card hands up to relabelling the suits (Burnside over the 24 permutations)."""
    total = 0
    for perm in itertools.permutations(range(suits)):
        seen, cycles = set(), []
        for s in range(suits):
            if s in seen:
                continue
            n, x = 0, s
            while x not in seen:
                seen.add(x)
                x = perm[x]
                n += 1
            cycles.append(n)
        poly = np.zeros(take + 1, dtype=object)
        poly[0] = 1
        for _ in range(ranks):
            for n in cycles:
                shifted = np.zeros_like(poly)
                shifted[n:] = poly[:take + 1 - n]
                poly = poly + shifted
        total += poly[take]
    return int(total // math.factorial(suits))


def load():
    boards = {}
    for path in sorted(DATA.glob('b*.npz')):
        z = np.load(path)
        board = tuple(int(v) for v in z['board'])
        boards[board] = (z['feats'], z['values'], z['chosen'])
    return boards


def stack(boards, which, hands):
    """Rows for the given boards and hand indices: features (n, 15, F), values, choices."""
    feats, values, chosen = [], [], []
    for board in which:
        f, v, c = boards[board]
        for seat in (0, 1):
            feats.append(f[seat, hands])
            values.append(v[seat, hands])
            chosen.append(c[seat, hands])
    return np.concatenate(feats), np.concatenate(values), np.concatenate(chosen)


def score(pick, values, chosen):
    best = values[np.arange(len(chosen)), chosen]
    regret = best - values[np.arange(len(chosen)), pick]
    return float(np.mean(pick == chosen)), float(regret.mean()), float(np.mean(regret > FLOOR))


def fit_trees(x, c, rounds=300, leaves=63):
    n, k, f = x.shape
    labels = np.zeros((n, k), dtype=np.int64)
    labels[np.arange(n), c] = 1
    model = HistGradientBoostingClassifier(max_iter=rounds, max_leaf_nodes=leaves, learning_rate=0.1,
                                           early_stopping=False, random_state=0)
    model.fit(x.reshape(-1, f), labels.ravel())
    nodes = sum(len(p.nodes) for each in model._predictors for p in each)
    return (lambda xs: model.predict_proba(xs.reshape(-1, f))[:, 1].reshape(len(xs), k)), nodes * 9


def fit_net(x, c, epochs=25, width=128):
    torch.manual_seed(0)
    n, k, f = x.shape
    mean, std = x.reshape(-1, f).mean(0), x.reshape(-1, f).std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(f, width), torch.nn.ReLU(),
                              torch.nn.Linear(width, width // 2), torch.nn.ReLU(),
                              torch.nn.Linear(width // 2, 1))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    xs = torch.tensor((x - mean) / std, dtype=torch.float32)
    ys = torch.tensor(c)
    for _ in range(epochs):
        order = torch.randperm(n)
        for at in range(0, n, 512):
            rows = order[at:at + 512]
            loss = torch.nn.functional.cross_entropy(net(xs[rows]).squeeze(-1), ys[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
    params = sum(p.numel() for p in net.parameters())

    def predict(xt):
        with torch.no_grad():
            return net(torch.tensor((xt - mean) / std, dtype=torch.float32)).squeeze(-1).numpy()
    return predict, params * 2


def bits(o):
    flag = 1 + 4 * o
    h = 0.0 if o in (0.0, 1.0) else -(o * math.log2(o) + (1 - o) * math.log2(1 - o))
    return flag, h + o * math.log2(14)


def main():
    began = time.perf_counter()
    boards = load()
    order = sorted(boards)
    hands = boards[order[0]][2].shape[1]
    train, rest = np.arange(int(TRAIN * hands)), np.arange(int(TRAIN * hands), hands)
    classes = distinct_hands()
    table = math.log2(15)
    names = [f'{b[0]}-{b[1]}' for b in order]
    tables = classes * 2 * len(order)
    print(f'{len(order)} boards ({", ".join(names)}), {hands} hands a seat; {classes:,} distinct '
          f'six-card hands, so the five boards\' tables are {tables * table / 8 / 2**20:.2f} MiB '
          f'at {table:.2f} bits a hand; exceptions at regret > {FLOOR:g}', flush=True)
    print('fitted: hands the model was fitted to (what a compressor stores); unseen: the rest, '
          'which stand for the other 99.5% of each table\n', flush=True)
    x, _, c = stack(boards, order, train)
    xr, vr, cr = stack(boards, order, rest)
    xf, vf, cf = stack(boards, order, train)

    def line(label, size, fitted, unseen):
        spread = size * 8 / tables
        flag, ent = bits(unseen[2])
        whole = min(flag, ent) + spread
        print(f'   {label:>26} {size / 1024:8.0f} KiB  fitted {fitted[0]:.3f} same, '
              f'{fitted[2]:.3f} override | unseen {unseen[0]:.3f} same, {unseen[1]:.4f} regret, '
              f'{unseen[2]:.3f} override | {whole:.2f} bits a hand, {table / whole:.2f}x the table',
              flush=True)

    print('baseline, no model:')
    for j, name in ((0, '`peg`: best EV pegging'), (1, '`ev`: the EV model')):
        line(name, 0, score(np.argmax(xf[..., j], axis=1), vf, cf),
             score(np.argmax(xr[..., j], axis=1), vr, cr))
    print('trees (boosted rounds x leaves):')
    for rounds, leaves in ((100, 31), (300, 63), (1000, 255)):
        predict, size = fit_trees(x, c, rounds, leaves)
        line(f'{rounds} x {leaves}', size, score(np.argmax(predict(xf), axis=1), vf, cf),
             score(np.argmax(predict(xr), axis=1), vr, cr))
    print('net (hidden widths):')
    for width in (64, 256, 1024):
        predict, size = fit_net(x, c, width=width)
        line(f'{width} x {width // 2}', size, score(np.argmax(predict(xf), axis=1), vf, cf),
             score(np.argmax(predict(xr), axis=1), vr, cr))
    print(f'\ndone in {(time.perf_counter() - began) / 60:.1f} min')


if __name__ == '__main__':
    sys.exit(main())
