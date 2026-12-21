"""
Robustness check: does the date of the retention test change the results?

The main simulation (src/simulate.py) tests retention 30 days after the study period ends (H_TEST = 30).
Cepeda et al. (2008) show that the best spacing depends on how long learners must remember, so this script
reruns the full grid (54 learner scenarios x kappa {0, 0.25, 0.5, 1} x 14 targets) with the test
7, 30, 90 and 365 days after the study period, and repeats the break-even comparison of src/breakeven.py
for each test date. The simulation itself is unchanged: simulate.simulate() is called with H_TEST set to
each test date, so the 30-day rows reproduce results/simulation.csv and results/breakeven.csv exactly.

Per test date and kappa it reports:
  - where learning per review (retention gain per review) peaks (median and range over scenarios),
  - in how many scenarios the peak lies below 0.85 (a trade-off between success and efficiency),
  - the engagement gain 0.85 needs to match the peak (median, 10th-90th percentile),
  - the gain implied by the dataset's pooled success-return effect (low and high estimate, median),
  - in how many trade-off scenarios the high implied gain covers the needed gain,
  - checks: retention peaks at 0.95; retention at 0.85 > 0.50; efficiency at 0.85 >= 0.50.
Collapsed cells (half-lives shrink with every review) are excluded, as in the main analysis.

Output: results/horizon_sensitivity.csv.
"""

import itertools
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
import simulate as sm                                   # noqa: E402
from breakeven import P0, P1, POOLED_REL, ELAST         # noqa: E402

HORIZONS = (7.0, 30.0, 90.0, 365.0)
OUT = 'results/horizon_sensitivity.csv'


def run_grid(theta):
    rows = []
    for H in HORIZONS:
        sm.H_TEST = H                                   # metrics() reads the module-level test date
        for h0, g, kappa, S, f in itertools.product(sm.H0S, sm.GS, sm.KAPPAS, sm.SS, sm.FS):
            for p in sm.P_STARS:
                m = sm.simulate(p, S, h0, g, kappa, f, theta)
                rows.append({'H': H, 'h0': h0, 'g': g, 'kappa': kappa, 'S': S, 'f_fail': f, 'p_star': p,
                             'retention': m['mean_retention'], 'eff': m['gain_per_review'], 'collapsed': m['collapsed']})
    sm.H_TEST = 30.0
    return pd.DataFrame(rows)


def summarise(d):
    out = []
    for (H, kappa), s in d.groupby(['H', 'kappa']):
        per = []
        for _, sc in s.groupby(['h0', 'g', 'S', 'f_fail']):
            ok = sc[~sc.collapsed]
            e = ok.set_index('p_star')['eff'].dropna()
            ret = ok.set_index('p_star')['retention']
            if P1 not in e.index:
                continue
            peak = e.idxmax()
            gap = max(P1 - peak, 0.0)
            per.append({'peak': peak, 'trade': peak < P1, 'need': e[peak] / e[P1] - 1,
                        'implied_low': gap / 0.1 * POOLED_REL[0] * ELAST, 'implied_high': gap / 0.1 * POOLED_REL[1] * ELAST,
                        'ret_peak_095': ret.idxmax() == 0.95,
                        'ret85_gt_50': (ret[P1] > ret[P0]) if P0 in ret.index else np.nan,
                        'eff85_ge_50': (e[P1] >= e[P0]) if P0 in e.index else np.nan})
        p = pd.DataFrame(per)
        t = p[p.trade]
        out.append({'test_days': H, 'kappa': kappa, 'scenarios': len(p),
                    'peak_median': p.peak.median(), 'peak_min': p.peak.min(), 'peak_max': p.peak.max(),
                    'tradeoff_scenarios': len(t),
                    'needed_gain_median_pct': 100 * t.need.median() if len(t) else 0.0,
                    'needed_gain_p10_pct': 100 * t.need.quantile(.1) if len(t) else 0.0,
                    'needed_gain_p90_pct': 100 * t.need.quantile(.9) if len(t) else 0.0,
                    'implied_low_median_pct': 100 * t.implied_low.median() if len(t) else 0.0,
                    'implied_high_median_pct': 100 * t.implied_high.median() if len(t) else 0.0,
                    'covered_high': int((t.implied_high >= t.need).sum()),
                    'retention_peak_at_095': int(p.ret_peak_095.sum()),
                    'retention_085_gt_050': int(p.ret85_gt_50.dropna().astype(bool).sum()),
                    'retention_comparable': int(p.ret85_gt_50.notna().sum()),
                    'efficiency_085_ge_050': int(p.eff85_ge_50.dropna().astype(bool).sum()),
                    'efficiency_comparable': int(p.eff85_ge_50.notna().sum())})
    return pd.DataFrame(out)


def main():
    _, thetas = sm.load_theta()
    theta = np.random.default_rng(sm.SEED).choice(thetas, sm.N)    # same item draw as simulate.py
    res = summarise(run_grid(theta))
    res.to_csv(OUT, index=False)
    pd.set_option('display.width', 200)
    print(res.round(2).to_string(index=False))
    print('wrote %s' % OUT)


if __name__ == '__main__':
    main()
