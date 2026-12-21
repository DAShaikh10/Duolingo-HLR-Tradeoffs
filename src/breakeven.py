"""
Step 5b(d): break-even analysis [S+I], used instead of claiming an engagement effect.

Assumption (stated, not tested): reviews done per user-month scale linearly with engagement E, so retained
items per user-month = E * e(p*), where e = retention gain per review (results/simulation.csv, 'gain_per_review').
Then a threshold p1 beats p0 only if E1/E0 >= e(p0)/e(p1), i.e. the required engagement uplift is
    required_uplift(p1 vs p0) = e(p0) / e(p1) - 1.
Computed for p1 = 0.85 against (i) the efficiency-maximising threshold of the same scenario and (ii) p0 = 0.5,
across the simulation grid (collapsed cells excluded, see simulate.py).

Outputs: results/breakeven.csv (one row per scenario and kappa) and a printed summary.
Run:  uv run python src/breakeven.py
"""

import numpy as np
import pandas as pd

SIM = 'results/simulation.csv'
P1, P0 = 0.85, 0.50
# Evidence from src/engagement.py, as a relative change in next-day return probability q per +0.1 success:
# pooled +1.08 to +1.66 pp on a base of 0.34 (3.2% to 4.9%). The within-user estimate is negative.
Q = 0.34
POOLED_REL = (0.0108 / Q, 0.0166 / Q)
# Link from q to engagement E [I]: with geometric continuation, active days ~ 1/(1-q), so the elasticity of E to q
# is q/(1-q), about 0.5. Order-of-magnitude only: next-day return is not engagement in reviews per month.
ELAST = Q / (1 - Q)


def main():
    d = pd.read_csv(SIM)
    d = d[(d.model != 'literal_fitted_theta') & (~d.collapsed)]
    rows = []
    for (h0, g, S, f, k), s in d.groupby(['h0', 'g', 'S', 'f_fail', 'kappa']):
        e = s.set_index('p_star')['gain_per_review'].dropna()
        ret = s.set_index('p_star')['mean_retention']
        if P1 not in e.index:
            continue
        peak = e.idxmax()
        rows.append({'h0': h0, 'g': g, 'S': S, 'f_fail': f, 'kappa': k, 'peak_p': peak, 'e_peak': e[peak], 'e_085': e[P1],
                     'e_050': e.get(P0, np.nan),
                     'req_uplift_vs_peak': e[peak] / e[P1] - 1,
                     'req_uplift_vs_050': e.get(P0, np.nan) / e[P1] - 1,
                     'retention_085_minus_050': ret[P1] - ret.get(P0, np.nan),
                     'delta_success_peak_to_085': P1 - peak})
    r = pd.DataFrame(rows)
    for tag, rel in zip(('low', 'high'), POOLED_REL):
        r['implied_uplift_%s_peak_to_085' % tag] = r['delta_success_peak_to_085'].clip(lower=0) / 0.1 * rel * ELAST
        r['implied_uplift_%s_050_to_085' % tag] = (P1 - P0) / 0.1 * rel * ELAST
    r.to_csv('results/breakeven.csv', index=False)

    print('scenarios per kappa: %s' % r.groupby('kappa').size().to_dict())
    # A trade-off between experienced success and efficiency exists only if the efficiency peak lies below 0.85;
    # if the peak is at or above 0.85, the efficient threshold also gives users more success.
    r['tradeoff'] = r.peak_p < P1
    print('\nShare of scenarios with a trade-off (efficiency peak below 0.85), and, among those, the engagement uplift (%)')
    print('that 0.85 needs to match the efficiency-maximising threshold:')
    share = r.groupby('kappa')['tradeoff'].mean()
    t = r[r.tradeoff].groupby('kappa')['req_uplift_vs_peak'].describe(percentiles=[.1, .5, .9])[['count', '10%', '50%', '90%', 'max']]
    t[['10%', '50%', '90%', 'max']] *= 100
    t = t.reindex(share.index)
    t['count'] = t['count'].fillna(0)
    t.insert(0, 'share_tradeoff', share)
    print(t.round(3).to_string())
    tr = r[r.tradeoff]
    tr = tr.assign(implied_low_pct=tr.implied_uplift_low_peak_to_085 * 100, implied_high_pct=tr.implied_uplift_high_peak_to_085 * 100,
                   covered_low=tr.implied_uplift_low_peak_to_085 >= tr.req_uplift_vs_peak,
                   covered_high=tr.implied_uplift_high_peak_to_085 >= tr.req_uplift_vs_peak)
    print('\nSame scenarios: uplift implied by the pooled dataset effect (scaled by each scenario\'s success gap, converted to')
    print('engagement with elasticity %.2f) vs the required uplift. Share of scenarios where implied >= required:' % ELAST)
    print(tr.groupby('kappa').agg(implied_low_pct_median=('implied_low_pct', 'median'), implied_high_pct_median=('implied_high_pct', 'median'),
                                  implied_high_pct_max=('implied_high_pct', 'max'), share_covered_low=('covered_low', 'mean'),
                                  share_covered_high=('covered_high', 'mean')).round(3).to_string())
    v = r[r.e_050.notna()]
    print('\nShare of scenarios where 0.85 is LESS efficient than 0.5, and median uplift needed in those (%):')
    w = v[v.req_uplift_vs_050 > 0].groupby('kappa')['req_uplift_vs_050'].median() * 100
    print(pd.DataFrame({'share': v.groupby('kappa').apply(lambda x: (x.req_uplift_vs_050 > 0).mean()), 'median_uplift_pct': w}).round(3).to_string())
    vv = v[v.req_uplift_vs_050 > 0]
    if len(vv):
        print('Those scenarios: required %.1f%% to %.1f%% vs implied by the pooled effect over the 35-point gap %.1f%% to %.1f%% '
              '(extrapolation: only 3%% of user-days have success below 0.7); covered (high): %.2f' % (
                  100 * vv.req_uplift_vs_050.min(), 100 * vv.req_uplift_vs_050.max(), 100 * vv.implied_uplift_low_050_to_085.iloc[0],
                  100 * vv.implied_uplift_high_050_to_085.iloc[0], (vv.implied_uplift_high_050_to_085 >= vv.req_uplift_vs_050).mean()))
    print('\nRetention at test, 0.85 minus 0.5: median %.2f, min %.2f (all kappa)' % (
        v.retention_085_minus_050.median(), v.retention_085_minus_050.min()))
    c = r[(r.h0 == 3) & (r.g == 1.5) & (r.S == 90) & (r.f_fail == 0.7)].set_index('kappa')
    print('\nCentral scenario:')
    print(c[['peak_p', 'e_peak', 'e_085', 'e_050', 'req_uplift_vs_peak', 'req_uplift_vs_050']].round(4).to_string())


if __name__ == '__main__':
    main()
