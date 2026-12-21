"""
Step 5b(b): empirical engagement proxy from the same dataset [E].

Per user-day (UTC day): experienced success = sum(session_correct) / sum(session_seen), review volume =
sum(session_seen), and whether the user is active again the next UTC day (daily retention, as in the paper's
Table 4). Tests whether higher experienced success goes together with returning, the premise behind the
85% assumption. Correlational only: motivated users both succeed and return.

Handling:
- The data span 13 UTC days; the first and last are partial. The first day is dropped as an origin day; the
  last day is only used for the outcome (origin days 2..12 of 13, outcome on days 3..13), and day fixed effects
  absorb the partial last day.
- Right-censoring: users with no row on the last day cannot be observed returning after it; that day is not an
  origin.
- Models: linear probability model with day dummies, controls (log volume, log mean history length, language
  pair) and user-clustered SEs; the same with user fixed effects (within-user variation only; users with a
  single origin day drop out); a logit as a robustness check; all with and without a minimum volume filter.

Outputs: results/engagement_bins.csv, results/engagement_regressions.csv.
Run:  uv run python src/engagement.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = 'data/settles.acl16.learning_traces.13m.csv.gz'
MIN_SEEN = 10                      # robustness filter: noisy success rates on tiny days
BIN_EDGES = [0, .7, .8, .9, .95, 1.0, 1.0001]
BIN_LABELS = ['<0.70', '0.70-0.80', '0.80-0.90', '0.90-0.95', '0.95-<1', '=1.00']


def user_days():
    d = pd.read_csv(DATA, usecols=['user_id', 'timestamp', 'session_seen', 'session_correct', 'history_seen',
                                   'learning_language', 'ui_language'])
    d['day'] = (d['timestamp'] // 86400).astype(int)
    d['lang'] = d['ui_language'] + '>' + d['learning_language']
    ud = d.groupby(['user_id', 'day']).agg(seen=('session_seen', 'sum'), correct=('session_correct', 'sum'),
                                           mean_hist=('history_seen', 'mean'),
                                           lang=('lang', lambda s: s.mode().iat[0])).reset_index()
    first, last = ud['day'].min(), ud['day'].max()
    active = set(zip(ud['user_id'], ud['day']))
    ud['returns'] = [(u, dd + 1) in active for u, dd in zip(ud['user_id'], ud['day'])]
    ud['returns'] = ud['returns'].astype(float)
    ud = ud[(ud['day'] > first) & (ud['day'] < last)].copy()        # drop partial first day; last day is outcome only
    ud['success'] = ud['correct'] / ud['seen']
    ud['log_seen'] = np.log(ud['seen'])
    ud['log_hist'] = np.log(ud['mean_hist'])
    print('origin days %d..%d | user-days %d | users %d | return rate %.3f | mean success %.3f' % (
        ud['day'].min(), ud['day'].max(), len(ud), ud['user_id'].nunique(), ud['returns'].mean(), ud['success'].mean()))
    return ud


def binned(ud):
    ud = ud.assign(bin=pd.cut(ud['success'], BIN_EDGES, labels=BIN_LABELS, right=False))
    g = ud.groupby('bin', observed=False)['returns']
    t = pd.DataFrame({'n': g.size(), 'return_rate': g.mean(), 'se': g.std() / np.sqrt(g.size())}).reset_index()
    return t


def design(ud, fe_user, extra=()):
    X = ud[['success', 'log_seen', 'log_hist'] + list(extra)].copy()
    X = X.join(pd.get_dummies(ud['day'], prefix='d', drop_first=True, dtype=float))
    if not fe_user:
        X = X.join(pd.get_dummies(ud['lang'], prefix='l', drop_first=True, dtype=float))
    return X


def fit(ud, name, fe_user=False, logit=False, extra=()):
    X, y = design(ud, fe_user, extra), ud['returns']
    groups = pd.factorize(ud['user_id'])[0]
    if fe_user:
        multi = ud.groupby('user_id')['day'].transform('size') > 1      # single-origin-day users carry no variation
        X, y, groups = X[multi.values], y[multi], groups[multi.values]
        ud = ud[multi]
        X = X - X.groupby(ud['user_id'].values).transform('mean')
        y = y - y.groupby(ud['user_id'].values).transform('mean')
        r = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': groups})
    elif logit:
        r = sm.Logit(y, sm.add_constant(X)).fit(disp=0, cov_type='cluster', cov_kwds={'groups': groups})
    else:
        r = sm.OLS(y, sm.add_constant(X)).fit(cov_type='cluster', cov_kwds={'groups': groups})
    b, se = r.params['success'], r.bse['success']
    if logit:                                           # average marginal effect of +0.1 success
        p = r.predict(sm.add_constant(X))
        b, se = b * (p * (1 - p)).mean(), se * (p * (1 - p)).mean()
    return {'spec': name, 'effect_of_+0.1_success_on_return_prob': 0.1 * b, 'se': 0.1 * se,
            'p_value': r.pvalues['success'], 'n': int(r.nobs), 'users': int(pd.Series(groups).nunique())}


def main():
    ud = user_days()
    bins = binned(ud)
    bins.to_csv('results/engagement_bins.csv', index=False)
    print('\n', bins.round(4).to_string(index=False))
    ud = ud.sort_values(['user_id', 'day'])
    ud['order'] = ud.groupby('user_id').cumcount()                   # user's n-th origin day
    rows = []
    for label, sub in (('all user-days', ud), ('volume >= %d' % MIN_SEEN, ud[ud['seen'] >= MIN_SEEN])):
        rows.append(fit(sub, label + ' | pooled LPM + controls'))
        rows.append(fit(sub, label + ' | pooled logit (AME)', logit=True))
        rows.append(fit(sub, label + ' | user FE LPM', fe_user=True))
        rows.append(fit(sub, label + ' | user FE LPM + day-order control', fe_user=True, extra=['order']))
        # a user's last origin day almost always has returns = 0 by construction: drop it as a check
        keep = sub['day'] < sub.groupby('user_id')['day'].transform('max')
        rows.append(fit(sub[keep], label + ' | user FE LPM, last origin day dropped', fe_user=True))
    res = pd.DataFrame(rows)
    res.to_csv('results/engagement_regressions.csv', index=False)
    print('\n', res.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
