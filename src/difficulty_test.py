"""
Step 3: empirical test of desirable difficulty.

Question: is a lower predicted recall p-hat at review i followed by a more positive
HLR residual (p - p-hat) at review i+1, i.e. more retention than the counts predict?
Also: does the observed half-life gain log2(h_{i+1}/h_i) rise as p-hat_i falls?

Data: test-split rows of results/hlr.*.seed42.preds (out-of-sample p-hat). Reviews are
chained per (user_id, lexeme_id) by timestamp. A link i -> i+1 is kept only if
history_seen[i+1] == history_seen[i] + session_seen[i]; broken links are dropped (the
rest of that chain still contributes its valid links).

Outputs: results/difficulty_bins.csv, results/difficulty_regressions.csv,
figures/difficulty_binned.png.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

PREDS = 'results/hlr.settles.acl16.learning_traces.13m.seed42.preds'
H_CAP = 273.99          # observed half-life is clipped at 274 days (MAX_HALF_LIFE)
BIN_EDGES = [0, .6, .7, .8, .9, .95, .99, 1.0001]
BIN_LABELS = ['<0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '0.95-0.99', '>=0.99']


def build_links():
    d = pd.read_csv(PREDS, sep='\t', dtype={'lexeme_id': str})
    d = d.sort_values(['user_id', 'lexeme_id', 'timestamp'], kind='stable').reset_index(drop=True)
    nxt = d.groupby(['user_id', 'lexeme_id'], sort=False).shift(-1)
    has_next = nxt['history_seen'].notna()
    ok = nxt['history_seen'] == d['history_seen'] + d['session_seen']
    print('rows %d | consecutive pairs %d | valid links %d (%.1f%%)' % (
        len(d), has_next.sum(), ok.sum(), 100 * ok.sum() / has_next.sum()))
    a, b = d[ok], nxt[ok]
    L = pd.DataFrame({
        'user_id': a['user_id'].values, 'lexeme_id': a['lexeme_id'].values,
        'phat_i': a['pp'].values, 'p_i': a['p'].values, 'h_i': a['h'].values,
        'res_next': (b['p'] - b['pp']).values,                      # HLR residual at i+1
        'gain': np.log2(b['h'].values / a['h'].values),             # observed half-life gain
        'log_seen_i': np.log1p(a['history_seen'].values),
        'acc_i': (a['history_correct'] / a['history_seen']).values,
        'log_sess_i': np.log1p(a['session_seen'].values),
        'log_lag_next': np.log1p(b['delta_days'].values),
    })
    L['h_next'] = b['h'].values
    L['uncensored'] = (L['h_i'] < H_CAP) & (L['h_next'] < H_CAP)
    L['drop10'] = 10 * (1 - L['phat_i'])        # coefficient = effect of a 0.1 lower p-hat_i
    return L


def binned(L):
    L = L.assign(bin=pd.cut(L['phat_i'], BIN_EDGES, labels=BIN_LABELS, right=False))
    rows = []
    for name, y, sub in (('residual', 'res_next', L), ('half_life_gain', 'gain', L),
                         ('half_life_gain_uncensored', 'gain', L[L['uncensored']])):
        g = sub.groupby('bin', observed=False)[y]
        t = pd.DataFrame({'outcome': name, 'n': g.size(), 'mean': g.mean(), 'se': g.std() / np.sqrt(g.size())})
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


def demean(df, cols, groups, iters=10):
    # absorb fixed effects by alternating group demeaning (exact in one pass for a single group)
    out = df[cols].copy()
    for _ in range(iters if len(groups) > 1 else 1):
        for g in groups:
            out = out - out.groupby(df[g]).transform('mean')
    return out


def fit(L, y, controls, fe):
    cols = ['drop10'] + controls
    if fe:
        D = demean(L, cols + [y], list(fe))
        X, Y = D[cols], D[[y]]
    else:
        X, Y = sm.add_constant(L[cols]), L[[y]]
    groups = pd.factorize(L['user_id'])[0]
    r = sm.OLS(Y, X).fit(cov_type='cluster', cov_kwds={'groups': groups})
    return r.params['drop10'], r.bse['drop10'], r.pvalues['drop10'], int(r.nobs)


def regressions(L):
    controls = ['log_seen_i', 'acc_i', 'log_sess_i', 'log_lag_next']
    specs = [('M1 bivariate', [], ()), ('M2 + controls', controls, ()),
             ('M3 + lexeme FE', controls, ('lexeme_id',)), ('M4 + user & lexeme FE', controls, ('user_id', 'lexeme_id'))]
    out = []
    for name, y, sub in (('residual at i+1', 'res_next', L), ('half-life gain', 'gain', L),
                         ('half-life gain, uncensored only', 'gain', L[L['uncensored']])):
        for sname, c, fe in specs:
            b, se, p, n = fit(sub, y, c, fe)
            out.append({'outcome': name, 'spec': sname, 'coef_per_0.1_lower_phat': b, 'se_cluster_user': se,
                        'p_value': p, 'n': n})
    return pd.DataFrame(out)


def main():
    L = build_links()
    print('uncensored links (both h < 274 d): %d (%.1f%%); share phat_i < 0.8: %.1f%%' % (
        L['uncensored'].sum(), 100 * L['uncensored'].mean(), 100 * (L['phat_i'] < .8).mean()))
    bins = binned(L)
    bins.to_csv('results/difficulty_bins.csv', index=False)
    print('\n', bins.round(4).to_string(index=False))
    reg = regressions(L)
    reg.to_csv('results/difficulty_regressions.csv', index=False)
    print('\n', reg.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
