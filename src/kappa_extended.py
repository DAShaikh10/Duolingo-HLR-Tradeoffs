"""
Extension of the step 4 grid to stronger recall dependence, kappa in {1.5, 2}, over the same 54 scenarios.
Reason: the report says where the efficiency peak sits if the gain grows faster than linearly in (1 - R).
Reuses simulate.simulate unchanged. Outputs results/simulation_kappa_ext.csv and prints peak counts per kappa.
"""

import itertools
import numpy as np
import pandas as pd
from simulate import load_theta, simulate, N, SEED, P_STARS, H0S, GS, SS, FS

KAPPAS_EXT = (1.5, 2.0)


def main():
    w, thetas = load_theta()
    theta = np.random.default_rng(SEED).choice(thetas, N)
    rows = []
    for h0, g, kappa, S, f in itertools.product(H0S, GS, KAPPAS_EXT, SS, FS):
        for p in P_STARS:
            rows.append({'model': 'B', 'h0': h0, 'g': g, 'kappa': kappa, 'S': S, 'f_fail': f,
                         **simulate(p, S, h0, g, kappa, f, theta)})
    df = pd.DataFrame(rows)
    df.to_csv('results/simulation_kappa_ext.csv', index=False)
    d = df[~df.collapsed & df.gain_per_review.notna()]
    peaks = d.loc[d.groupby(['h0', 'g', 'S', 'f_fail', 'kappa'])['gain_per_review'].idxmax()]
    print('scenarios per kappa (non-collapsed):', peaks.groupby('kappa').size().to_dict())
    print(pd.crosstab(peaks.p_star, peaks.kappa).sort_index(ascending=False).to_string())
    print('min peak per kappa:', peaks.groupby('kappa').p_star.min().to_dict())
    c = peaks[(peaks.h0 == 3) & (peaks.g == 1.5) & (peaks.S == 90) & (peaks.f_fail == 0.7)]
    print('central peaks:', c.set_index('kappa').p_star.to_dict())
    # also the existing grid, for reference on the same footing (p* at 0.60 or below)
    s = pd.read_csv('results/simulation.csv')
    s = s[(s.model != 'literal_fitted_theta') & ~s.collapsed & s.gain_per_review.notna()]
    pk = s.loc[s.groupby(['h0', 'g', 'S', 'f_fail', 'kappa'])['gain_per_review'].idxmax()]
    print('\nexisting grid, kappa=1 peaks:\n', pk[pk.kappa == 1].p_star.value_counts().sort_index(ascending=False).to_string())

if __name__ == '__main__':
    main()


def cap_check():
    """Does the 274 d half-life cap drive model A's efficiency peak? Rerun A with a 10^6 d cap, all 54 scenarios."""
    import simulate as S
    w, thetas = load_theta()
    theta = np.random.default_rng(SEED).choice(thetas, N)
    out = {}
    for cap in (274.0, 1e6):
        S.MAX_H = cap
        peaks = []
        for h0, g, s_, f in itertools.product(H0S, GS, SS, FS):
            r = pd.DataFrame([{'p': p, **S.simulate(p, s_, h0, g, 0.0, f, theta)} for p in P_STARS])
            r = r[~r.collapsed & r.gain_per_review.notna()]
            peaks.append(r.loc[r.gain_per_review.idxmax(), 'p'])
        out[cap] = pd.Series(peaks).value_counts().sort_index(ascending=False).to_dict()
    print('model A efficiency peaks over 54 scenarios, by half-life cap:', out)


if __name__ == '__main__':
    cap_check()
