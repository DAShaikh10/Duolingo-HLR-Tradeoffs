"""
Step 4: simulate review schedules at target recall p* under two learner models.

Nested family (B contains A):
  after a successful review at recall R the half-life is multiplied by
      1 + (g - 1) * ((1 - R) / (1 - R_REF)) ** kappa
  kappa = 0  -> model A: constant gain g per success, independent of recall at review time.
  kappa > 0  -> model B: gain tilts toward harder reviews (lower R) and shrinks toward 0 as R -> 1.
  kappa = 1 is the FSRS-like case (gain proportional to 1 - R; literature value to verify in step 6).
  R_REF = 0.9 anchors g at the dataset's typical recall (mean observed p is about 0.9), so g is the
  gain in the regime the data cover and kappa describes the tilt away from it.
  after a failed review the half-life is multiplied by f_fail (sensitivity: 0.5 harsh, 0.9 mild; the fitted
  HLR implies about 0.95 for a first failure). If p* is low and f_fail is harsh, expected log-growth is
  negative, so the half-life and the intervals collapse and review counts explode; that regime is an
  artefact of the failure assumption and is flagged in the report.
Scheduling is by the learner's true half-life (oracle), so recall at every review equals p*
and success ~ Bernoulli(p*): experienced success rate = p* by construction.

Assumed inputs (explicit, with a sensitivity grid; none is fitted):
  h0 = initial half-life of a fresh item (days), scaled per item by 2^theta from the empirical
  lexeme weights; g = per-success gain; kappa = recall-dependent extra gain; S = study period (days);
  H = days between the end of study and the retention test.

Also runs the plan-literal model A (fitted HLR Theta, h = 2^(Theta.x)) as a degenerate case.

Outputs: results/simulation.csv.   Run:  uv run python src/simulate.py
"""

import itertools
import numpy as np
import pandas as pd

WEIGHTS = 'results/hlr.settles.acl16.learning_traces.13m.seed42.weights'
OUT = 'results/simulation.csv'
N = 10000
SEED = 42
MIN_H, MAX_H = 15.0 / (24 * 60), 274.0     # paper's half-life bounds, kept for comparability
R_REF = 0.9                                # recall at which the gain equals g (anchor)
H_TEST = 30.0                              # days between end of study and retention test
P_STARS = [round(0.30 + 0.05 * i, 2) for i in range(14)]
H0S, GS, KAPPAS, SS, FS = (1.0, 3.0, 7.0), (1.2, 1.5, 2.0), (0.0, 0.25, 0.5, 1.0), (30, 90), (0.5, 0.7, 0.9)
CENTRAL = dict(h0=3.0, g=1.5, S=90, f_fail=0.7)


def load_theta():
    w = pd.read_csv(WEIGHTS, sep='\t', header=None, names=['k', 'v']).set_index('k')['v']
    return w, w[w.index.str.contains(':')].values


def metrics(p, n_rev, t_last, h, h_start, S, capped, collapsed=False):
    ret = 2.0 ** (-(S + H_TEST - t_last) / h)
    base = 2.0 ** (-(S + H_TEST) / h_start)            # same item with no review at all
    mr, mret, mbase = n_rev.mean(), ret.mean(), base.mean()
    return {'p_star': p, 'mean_reviews': mr, 'mean_retention': mret, 'baseline_retention': mbase,
            'mean_log2_halflife_gain': float(np.mean(np.log2(h / h_start))),
            'frac_at_cap': float(capped.mean()),
            'gain_per_review': (mret - mbase) / mr if mr > 0.05 else np.nan,   # retention gain per review
            'reviews_per_retained': mr / mret,
            'hl_gain_per_review': float(np.mean(np.log2(h / h_start))) / mr if mr > 0.05 else np.nan,
            'collapsed': collapsed}             # expected log half-life growth per review is negative


def simulate(p, S, h0, g, kappa, f_fail, theta):
    rng = np.random.default_rng(SEED)
    k = -np.log2(p)                                     # interval = k * h
    h_start = np.clip(h0 * 2.0 ** theta, MIN_H, MAX_H)
    h, t_last, n_rev = h_start.copy(), np.zeros(len(theta)), np.zeros(len(theta))
    grow = 1 + (g - 1) * ((1 - p) / (1 - R_REF)) ** kappa   # success multiplier at recall R = p
    for _ in range(5000):
        nxt = t_last + k * h
        due = nxt <= S
        if not due.any():
            break
        ok = rng.random(len(h)) < p
        h = np.where(due, np.clip(h * np.where(ok, grow, f_fail), MIN_H, MAX_H), h)
        t_last = np.where(due, nxt, t_last)
        n_rev += due
    collapsed = bool(p * np.log(grow) + (1 - p) * np.log(f_fail) < 0)
    return metrics(p, n_rev, t_last, h, h_start, S, h >= MAX_H, collapsed)


def simulate_literal(p, S, w, theta):
    # plan-literal A: h = clip(2^(Theta.x)), x = (sqrt(1+right), sqrt(1+wrong), 1, lexeme)
    rng = np.random.default_rng(SEED)
    k = -np.log2(p)
    n = len(theta)
    right, wrong = np.zeros(n), np.zeros(n)
    hf = lambda: np.clip(2.0 ** (w['bias'] + w['right'] * np.sqrt(1 + right) + w['wrong'] * np.sqrt(1 + wrong) + theta), MIN_H, MAX_H)
    h_start = hf()
    t_last, n_rev = np.zeros(n), np.zeros(n)
    for _ in range(5000):
        nxt = t_last + k * hf()
        due = nxt <= S
        if not due.any():
            break
        ok = rng.random(n) < p
        right, wrong = right + (due & ok), wrong + (due & ~ok)
        t_last, n_rev = np.where(due, nxt, t_last), n_rev + due
    h = hf()
    return metrics(p, n_rev, t_last, h, h_start, S, h >= MAX_H)


def main():
    w, thetas = load_theta()
    theta = np.random.default_rng(SEED).choice(thetas, N)     # empirical lexeme weights
    rows = []
    for S in SS:
        for p in P_STARS:
            rows.append({'model': 'literal_fitted_theta', 'h0': np.nan, 'g': np.nan, 'kappa': np.nan, 'S': S,
                         **simulate_literal(p, S, w, theta)})
    for h0, g, kappa, S, f in itertools.product(H0S, GS, KAPPAS, SS, FS):
        for p in P_STARS:
            rows.append({'model': 'A' if kappa == 0 else 'B', 'h0': h0, 'g': g, 'kappa': kappa, 'S': S, 'f_fail': f,
                         **simulate(p, S, h0, g, kappa, f, theta)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print('wrote %s (%d rows)' % (OUT, len(df)))

    c = df[(df.h0 == CENTRAL['h0']) & (df.g == CENTRAL['g']) & (df.S == CENTRAL['S']) & (df.f_fail == CENTRAL['f_fail'])]
    print('\nCentral scenario (h0=%g d, g=%g, S=%d d, f_fail=%g, test at +%d d): retention at test; reviews per item under A' % (
        CENTRAL['h0'], CENTRAL['g'], CENTRAL['S'], CENTRAL['f_fail'], H_TEST))
    piv = c.pivot(index='p_star', columns='kappa', values='mean_retention').round(3)
    rev = c[c.kappa == 0].set_index('p_star')['mean_reviews'].round(2)
    piv.insert(0, 'reviews(A)', rev)
    print(piv.to_string())

    # where do the rankings sit, and do they flip between A and B? (collapsed cells excluded)
    METRICS = {'ret': 'mean_retention', 'eff': 'gain_per_review', 'hlpr': 'hl_gain_per_review', 'hl': 'mean_log2_halflife_gain'}
    out = []
    for (h0, g, S, f), s in df[df.model != 'literal_fitted_theta'].groupby(['h0', 'g', 'S', 'f_fail']):
        r = {'h0': h0, 'g': g, 'S': S, 'f_fail': f}
        for kappa, k in s.groupby('kappa'):
            k = k[~k.collapsed]
            for name, col in METRICS.items():
                kk = k[k[col].notna()]
                r['%s_k%g' % (name, kappa)] = kk.loc[kk[col].idxmax(), 'p_star'] if len(kk) else np.nan
        out.append(r)
    res = pd.DataFrame(out)
    res.to_csv('results/simulation_argmax.csv', index=False)
    print('\nargmax over p* (non-collapsed cells): number of the %d scenarios per kappa' % len(res))
    for name in METRICS:
        t = pd.DataFrame({k: res['%s_k%g' % (name, k)].value_counts() for k in KAPPAS}).fillna(0).astype(int).sort_index(ascending=False)
        print('\n%s  (rows = peak p*, columns = kappa)\n%s' % (METRICS[name], t.to_string()))


if __name__ == '__main__':
    main()
