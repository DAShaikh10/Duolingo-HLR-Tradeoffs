"""
Monte Carlo error of the learner simulation (the limitation the report names).

The simulation has two random ingredients: which N = 10,000 lexeme weights are drawn for the items, and the
Bernoulli success/failure of each review. The headline grid uses one seed (42). Here the whole grid
(54 scenarios x kappa in {0, .25, .5, 1, 1.5, 2} x 14 targets) is rerun under R independent seeds, and we ask
how much the reported quantities move:
  1. standard error of mean reviews, retention and efficiency in the central scenario;
  2. how often the efficiency peak p* of seed 42 reappears, and how far it moves, per kappa;
  3. whether the headline counts (retention highest at 0.95; 0.85 beats 0.5; efficiency peak ranges) change.

Outputs: results/monte_carlo_cells.csv (per seed, scenario, p*), results/monte_carlo_summary.txt.
"""

import itertools
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import simulate as S

KAPPAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
R = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SEEDS = list(range(1000, 1000 + R))


def run_seed(seed):
    w, thetas = S.load_theta()
    theta = np.random.default_rng(seed).choice(thetas, S.N)
    S.SEED = seed                                        # simulate() reads this at call time
    rows = []
    for h0, g, kappa, s_, f in itertools.product(S.H0S, S.GS, KAPPAS, S.SS, S.FS):
        for p in S.P_STARS:
            r = S.simulate(p, s_, h0, g, kappa, f, theta)
            rows.append({'seed': seed, 'h0': h0, 'g': g, 'kappa': kappa, 'S': s_, 'f_fail': f, **r})
    return pd.DataFrame(rows)


def main():
    with Pool() as pool:
        df = pd.concat(pool.map(run_seed, SEEDS), ignore_index=True)
    df.to_csv('results/monte_carlo_cells.csv', index=False)
    print('wrote results/monte_carlo_cells.csv (%d rows, %d seeds)' % (len(df), R))


if __name__ == '__main__':
    main()
