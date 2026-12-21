"""
Summarise results/monte_carlo_cells.csv (src/monte_carlo.py): how much do the report's numbers move with the seed?
Writes results/monte_carlo_summary.txt and prints it.
"""

import numpy as np
import pandas as pd

d = pd.read_csv('results/monte_carlo_cells.csv')
ref = pd.concat([pd.read_csv('results/simulation.csv').query("model != 'literal_fitted_theta'").drop(columns='model'),
                 pd.read_csv('results/simulation_kappa_ext.csv').drop(columns='model')], ignore_index=True)
KEY = ['h0', 'g', 'kappa', 'S', 'f_fail']
SCEN = KEY
out = []
P = out.append
seeds = d.seed.nunique()
P('Monte Carlo error: %d independent seeds (item draw and review outcomes), N = 10,000 items per run, full grid.' % seeds)
P('Reference = the seed-42 grid used in the report.\n')

# 1. standard errors in the central scenario
c = d[(d.h0 == 3) & (d.g == 1.5) & (d.S == 90) & (d.f_fail == 0.7)]
cr = ref[(ref.h0 == 3) & (ref.g == 1.5) & (ref.S == 90) & (ref.f_fail == 0.7)]
P('1. Central scenario (h0=3, g=1.5, S=90, f=0.7): across-seed mean, SD and seed-42 value')
rows = []
for kappa in (0.0, 1.0):
    for p in (0.5, 0.85, 0.95):
        s = c[(c.kappa == kappa) & (c.p_star == p)]
        r42 = cr[(cr.kappa == kappa) & (cr.p_star == p)].iloc[0]
        for col, nm in (('mean_reviews', 'reviews'), ('mean_retention', 'retention'), ('gain_per_review', 'efficiency')):
            rows.append({'kappa': kappa, 'p*': p, 'metric': nm, 'mean': s[col].mean(), 'sd': s[col].std(),
                         'rel_sd_%': 100 * s[col].std() / s[col].mean(), 'seed42': r42[col]})
t = pd.DataFrame(rows)
P(t.round(4).to_string(index=False))
P('\n   largest relative SD over these rows: %.2f%%; largest |seed42 - mean| in SDs: %.1f' % (
    t['rel_sd_%'].max(), (abs(t.seed42 - t['mean']) / t.sd).max()))

# 2. relative SD over the whole grid (non-collapsed)
g = d[~d.collapsed].groupby(KEY + ['p_star'])
st = g.agg(rev_m=('mean_reviews', 'mean'), rev_s=('mean_reviews', 'std'), ret_m=('mean_retention', 'mean'),
           ret_s=('mean_retention', 'std'), eff_m=('gain_per_review', 'mean'), eff_s=('gain_per_review', 'std'))
for a in ('rev', 'ret', 'eff'):
    st[a + '_rel'] = 100 * st[a + '_s'] / st[a + '_m']
P('\n2. Across-seed relative SD over all non-collapsed cells (%): median / 95th pct / max')
for a, nm in (('rev', 'reviews'), ('ret', 'retention'), ('eff', 'efficiency')):
    P('   %-10s %.3f / %.3f / %.3f' % (nm, st[a + '_rel'].median(), st[a + '_rel'].quantile(.95), st[a + '_rel'].max()))

# 3. stability of the efficiency peak
dd = d[~d.collapsed & d.gain_per_review.notna()]
pk = dd.loc[dd.groupby(['seed'] + SCEN)['gain_per_review'].idxmax(), ['seed'] + SCEN + ['p_star']].rename(columns={'p_star': 'peak'})
rr = ref[~ref.collapsed & ref.gain_per_review.notna()]
pk42 = rr.loc[rr.groupby(SCEN)['gain_per_review'].idxmax(), SCEN + ['p_star']].rename(columns={'p_star': 'peak42'})
m = pk.merge(pk42, on=SCEN)
m['same'] = np.isclose(m.peak, m.peak42)
m['within1'] = abs(m.peak - m.peak42) <= 0.05 + 1e-9
m['shift'] = (m.peak - m.peak42).abs()
P('\n3. Efficiency peak p* versus the seed-42 peak (all seeds x scenarios), by kappa')
s3 = m.groupby('kappa').agg(scenarios=('peak42', 'size'), same=('same', 'mean'), within_one_step=('within1', 'mean'),
                            max_shift=('shift', 'max'))
s3['scenarios'] //= seeds
P(s3.round(3).to_string())
P('   (one step = 0.05; the grid of targets is 0.30 to 0.95)')

# 4. headline counts per seed
P('\n4. Headline counts per seed (seed-42 value in brackets): min / median / max over seeds')
band = {0.0: (0.90, 0.95), 1.0: (0.60, 0.80), 1.5: (0.55, 0.70), 2.0: (0.45, 0.70)}
for kappa, (lo, hi) in band.items():
    q = pk[pk.kappa == kappa]
    n = q.groupby('seed').apply(lambda x: ((x.peak >= lo - 1e-9) & (x.peak <= hi + 1e-9)).sum())
    n42 = ((pk42[pk42.kappa == kappa].peak42 >= lo - 1e-9) & (pk42[pk42.kappa == kappa].peak42 <= hi + 1e-9)).sum()
    P('   kappa=%g: efficiency peak in %.2f-%.2f in %d / %d / %d of %d scenarios  [seed 42: %d]' % (
        kappa, lo, hi, n.min(), n.median(), n.max(), len(pk42[pk42.kappa == kappa]), n42))
med = pk[pk.kappa == 1.0].groupby('seed').peak.median()
P('   kappa=1 median peak across seeds: %.2f - %.2f' % (med.min(), med.max()))
shift = pk.pivot_table(index=['seed'] + [k for k in SCEN if k != 'kappa'], columns='kappa', values='peak')
sh = (shift[0.0] - shift[1.0])
P('   shift in peak from A to kappa=1: min %.2f, median %.2f, max %.2f (seed 42: 0.10-0.30, median 0.20)' % (
    sh.min(), sh.median(), sh.max()))

rall = d.copy()
retpk = rall.loc[rall.groupby(['seed'] + SCEN)['mean_retention'].idxmax(), ['seed'] + SCEN + ['p_star']]
lo_k = retpk[retpk.kappa <= 1.0]
n95 = lo_k.groupby('seed').apply(lambda x: (x.p_star >= 0.95 - 1e-9).sum())
hi_k = retpk[retpk.kappa >= 1.5]
nhi = hi_k.groupby('seed').apply(lambda x: (x.p_star < 0.95 - 1e-9).sum())
P('   retention highest at 0.95, kappa <= 1: %d / %d / %d of %d  [seed 42: all 216]' % (n95.min(), n95.median(), n95.max(), lo_k.groupby('seed').size().iloc[0]))
P('   retention peaks below 0.95, kappa >= 1.5: %d / %d / %d of %d  [seed 42: 72 of 108]' % (nhi.min(), nhi.median(), nhi.max(), hi_k.groupby('seed').size().iloc[0]))

a = d[~d.collapsed & (d.kappa <= 1.0) & d.p_star.isin([0.5, 0.85])].pivot_table(index=['seed'] + SCEN, columns='p_star', values='mean_retention').dropna()
a['diff'] = a[0.85] - a[0.5]
n_hi = a.groupby('seed')['diff'].apply(lambda x: (x > 0).sum())
P('   retention at 0.85 above 0.5 (0.5 not collapsed): %d / %d / %d of %d  [seed 42: all 174]; median gain %.2f - %.2f' % (
    n_hi.min(), n_hi.median(), n_hi.max(), a.groupby('seed').size().iloc[0],
    a.groupby('seed')['diff'].median().min(), a.groupby('seed')['diff'].median().max()))

# 5. break-even (kappa <= 1): trade-off counts and required uplift
e = d[~d.collapsed & (d.kappa <= 1.0) & (d.kappa > 0)]
rows = []
for (seed, *k), s in e.groupby(['seed'] + SCEN):
    s = s.set_index('p_star')['gain_per_review'].dropna()
    if 0.85 not in s.index:
        continue
    rows.append({'seed': seed, 'kappa': k[SCEN.index('kappa')], 'peak': s.idxmax(), 'req': s.max() / s[0.85] - 1})
b = pd.DataFrame(rows)
b['trade'] = b.peak < 0.85
P('\n5. Break-even (kappa 0.25 / 0.5 / 1): scenarios with a trade-off, and median required uplift among them (%)')
tt = b.groupby(['kappa', 'seed']).trade.sum().groupby('kappa').agg(['min', 'median', 'max'])
mu = b[b.trade].groupby(['kappa', 'seed']).req.median().groupby('kappa').agg(['min', 'median', 'max']) * 100
P('   trade-off count over seeds (seed 42: 4 / 23 / 53 of 54):\n' + tt.to_string())
P('   median required uplift %, over seeds:\n' + mu.round(2).to_string())

txt = '\n'.join(out)
open('results/monte_carlo_summary.txt', 'w').write(txt + '\n')
print(txt)
