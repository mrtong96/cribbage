"""
The removal EV model's win surface against the two-deck one it replaces (DESIGN.md §4.6b, §4.3r).

Each surface is the EV model against itself, a hand's joint award sampled in independent blocks.
The removal surface's error is its own blocks' spread; the two-deck pooled surface's is the `-b`
half's blocks, scaled to the pooled hand count, since only that half kept its blocks.
"""
import sys

import numpy as np

sys.path.insert(0, '/Users/mtong/src/cribbage')

from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402

R = '/Users/mtong/src/cribbage/version_6/runs/'
BOARDS = [(0, 0), (60, 60), (90, 90), (100, 100), (105, 105), (110, 110), (115, 115),
          (118, 118), (120, 120), (120, 115), (115, 120), (110, 120), (120, 110)]


def outcomes(path):
    got = np.load(path)
    return lattice.Outcomes(STANDARD, got['joint'], got['first'], int(got['hands']))


def blocks(path):
    got = np.load(path)
    return [lattice.Outcomes(STANDARD, j, f, int(h))
            for j, f, h in zip(got['joint'], got['first'], got['hands'])]


def means(one):
    """Mean points a hand to the pone and to the dealer, and their per-hand SDs."""
    pone = one.joint.sum(axis=1) / one.hands
    dealer = one.joint.sum(axis=0) / one.hands
    at = np.arange(len(pone))
    out = []
    for dist in (pone, dealer):
        mu = dist @ at
        out.append((mu, np.sqrt(dist @ (at - mu) ** 2)))
    return out


def surface(one):
    return lattice.solved(one, one)[..., lattice.HERO_PONE]


def error(parts, total_hands):
    """Each board's W standard error at `total_hands`, from the blocks' spread."""
    each = np.array([surface(one) for one in parts])
    per_block = np.mean([one.hands for one in parts])
    return each.std(axis=0, ddof=1) * np.sqrt(per_block / total_hands)


def main():
    old, new = outcomes(R + 'wblind-standard-r08-pooled.npz'), \
        outcomes(R + 'wblind-standard-removal-r16.npz')
    old_err = error(blocks(R + 'wblind-standard-r08-b-blocks.npz'), old.hands)
    new_err = error(blocks(R + 'wblind-standard-removal-r16-blocks.npz'), new.hands)
    print(f'two-deck r08: {old.hands:,} hands   removal r16: {new.hands:,} hands\n')
    for name, one in (('two-deck r08', old), ('removal r16', new)):
        (p, ps), (d, ds) = means(one)
        print(f'  {name:13s} pone {p:6.3f} (sd {ps:.2f})  dealer {d:6.3f} (sd {ds:.2f})  '
              f'dealer edge {d - p:+.3f}')
    (p0, ps0), (d0, ds0) = means(old)
    (p1, ps1), (d1, ds1) = means(new)
    se_p = np.hypot(ps0 / np.sqrt(old.hands), ps1 / np.sqrt(new.hands))
    se_d = np.hypot(ds0 / np.sqrt(old.hands), ds1 / np.sqrt(new.hands))
    print(f'  change        pone {p1 - p0:+.3f} +/- {se_p:.3f}   dealer {d1 - d0:+.3f} +/- '
          f'{se_d:.3f}   (hand totals; pegging, shows and crib together)\n')
    w0, w1 = surface(old), surface(new)
    print(f'{"board":>10}{"two-deck":>10}{"removal":>10}{"change":>10}{"+/-":>8}{"z":>7}')
    for p, d in BOARDS:
        se = np.hypot(old_err[p, d], new_err[p, d])
        diff = w1[p, d] - w0[p, d]
        z = diff / se if se > 0 else 0.0
        print(f'{f"{p},{d}":>10}{w0[p, d]:10.4f}{w1[p, d]:10.4f}{diff:+10.4f}{se:8.4f}{z:+7.1f}')
    se = np.hypot(old_err, new_err)
    #: boards still in play: where W is pinned at 0 or 1 the blocks barely move and z is noise
    live = (se > 1e-4) & (np.minimum(w0, w1) > 0.01) & (np.maximum(w0, w1) < 0.99)
    z = np.zeros_like(se)
    z[live] = (w1 - w0)[live] / se[live]
    worst = np.unravel_index(np.argmax(np.abs(z)), z.shape)
    print(f'\nover the {live.sum():,} boards in play (W in 0.01-0.99): '
          f'|z| > 3 at {(np.abs(z) > 3).sum():,}, '
          f'largest {z[worst]:+.1f} at {worst[0]},{worst[1]} '
          f'({w0[worst]:.4f} -> {w1[worst]:.4f}); mean |change| '
          f'{np.abs(w1 - w0)[live].mean():.4f}')


if __name__ == '__main__':
    main()
