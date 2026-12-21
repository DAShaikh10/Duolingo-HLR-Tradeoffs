"""
Step 2: how does the target recall p* change review intervals under HLR?

Under the forgetting curve p = 2^(-delta/h), a review is due when predicted recall
falls to p*, i.e. delta*(p*) = -h * log2(p*). Using the fitted half-lives h-hat of the
test rows (results/hlr.*.seed42.preds), this sweeps p* and reports, per group:
interval delta*, reviews per item over a horizon T, and workload per 1,000 items.

h-hat is held fixed per row (no growth after a review); that dynamic is step 4.
Groups: overall, by language pair, by lexeme-difficulty quartile (lexeme weight
theta from results/hlr.*.seed42.weights; Q1 = hardest = most negative theta).
"""

import csv
import gzip
import math
import statistics
import sys

sys.path.insert(0, 'src')
from hlr import pclip

DATA = 'data/settles.acl16.learning_traces.13m.csv.gz'
PREDS = 'results/hlr.settles.acl16.learning_traces.13m.seed42.preds'
WEIGHTS = 'results/hlr.settles.acl16.learning_traces.13m.seed42.weights'
OUT = 'results/thresholds.csv'

P_STARS = [round(0.30 + 0.05 * i, 2) for i in range(14)]   # 0.30 ... 0.95
HORIZONS = (30, 90)                                         # days
PCTS = (10, 25, 75, 90)                                     # spread of h-hat within a group


def load_test_rows():
    # last 10% of the file = the test split used by hlr.py; join to preds by position
    with gzip.open(DATA, 'rt', newline='') as f:
        rows = [(pclip(float(r['p_recall'])), int(r['timestamp']),
                 '%s:%s' % (r['learning_language'], r['lexeme_string']))
                for r in csv.DictReader(f)]
    return rows[int(0.9 * len(rows)):]


def load_preds(test):
    recs = []
    with open(PREDS) as f:
        next(f)
        for i, line in enumerate(f):
            c = line.rstrip('\n').split('\t')
            assert abs(float(c[0]) - test[i][0]) < 5e-5 and int(c[6]) == test[i][1], 'row misalignment'
            recs.append((float(c[3]), c[4], test[i][2]))   # h-hat, lang, lexeme key
    assert len(recs) == len(test)
    return recs


def load_weights():
    w = {}
    with open(WEIGHTS) as f:
        for line in f:
            k, v = line.rstrip('\n').rsplit('\t', 1)
            w[k] = float(v)
    return w


def quartile_of(recs, weights):
    # quartile cut points over distinct lexemes, so every lexeme counts once
    keys = sorted({k for _, _, k in recs if k in weights}, key=weights.get)
    cuts = [weights[keys[len(keys) * q // 4]] for q in (1, 2, 3)]
    def q(k):
        if k not in weights:
            return None
        return 'Q%d' % (1 + sum(weights[k] >= c for c in cuts))
    return q


def summarise(label, value, hs, writer, out):
    n = len(hs)
    srt = sorted(hs)
    pct = {q: srt[min(n - 1, int(n * q / 100))] for q in PCTS}   # h at each percentile
    med_h, mean_h = statistics.median(hs), sum(hs) / n
    mean_inv_h = sum(1 / h for h in hs) / n
    for p in P_STARS:
        k = -math.log2(p)                      # delta* = k * h
        row = {'group': label, 'value': value, 'p_star': p, 'n': n,
               'median_h_days': med_h,
               'median_interval_days': k * med_h,
               'mean_interval_days': k * mean_h,
               **{'interval_p%d_days' % q: k * pct[q] for q in PCTS},
               'interval_ratio_vs_0.5': k / 1.0}   # -log2(p*)/-log2(0.5)
        for T in HORIZONS:
            row['reviews_per_item_%dd_typical' % T] = T / (k * med_h)   # item with median h
            row['reviews_per_1000_items_%dd_mean' % T] = 1000 * T * mean_inv_h / k
        writer.writerow(row)
        out.append(row)


def main():
    test = load_test_rows()
    recs = load_preds(test)
    weights = load_weights()
    quart = quartile_of(recs, weights)
    print('test rows: %d, rows with lexeme weight: %d' % (len(recs), sum(k in weights for _, _, k in recs)))

    groups = {('overall', 'all'): [h for h, _, _ in recs]}
    for h, lang, key in recs:
        groups.setdefault(('language', lang), []).append(h)
        q = quart(key)
        if q:
            groups.setdefault(('lexeme_quartile', q), []).append(h)

    out = []
    fields = ['group', 'value', 'p_star', 'n', 'median_h_days', 'median_interval_days', 'mean_interval_days'] + \
             ['interval_p%d_days' % q for q in PCTS] + ['interval_ratio_vs_0.5'] + ['reviews_per_item_%dd_typical' % T for T in HORIZONS] + \
             ['reviews_per_1000_items_%dd_mean' % T for T in HORIZONS]
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for (label, value), hs in sorted(groups.items()):
            summarise(label, value, hs, w, out)
    print('wrote %s (%d rows)' % (OUT, len(out)))

    print('\nOverall: median h = %.2f d, mean h = %.2f d' % (
        statistics.median(groups[('overall', 'all')]), sum(groups[('overall', 'all')]) / len(groups[('overall', 'all')])))
    print('%6s %14s %14s %12s %14s' % ('p*', 'median Δ* (d)', 'mean Δ* (d)', 'Δ*/Δ*(0.5)', 'reviews/90d'))
    for r in out[:len(P_STARS)]:
        print('%6.2f %14.2f %14.2f %12.3f %14.2f' % (
            r['p_star'], r['median_interval_days'], r['mean_interval_days'],
            r['interval_ratio_vs_0.5'], r['reviews_per_item_90d_typical']))
    print('\nInterval Δ* in days, median [p10, p25, p75, p90], at p*=0.5 and p*=0.85:')
    for label, values in (('overall', ['all']), ('lexeme_quartile', ['Q1', 'Q2', 'Q3', 'Q4']),
                          ('language', sorted({v for g, v in groups if g == 'language'}))):
        for v in values:
            rs = {r['p_star']: r for r in out if r['group'] == label and r['value'] == v}
            def fmt(r):
                return '%6.1f [%5.1f %5.1f %5.1f %5.1f]' % (r['median_interval_days'], *[r['interval_p%d_days' % q] for q in PCTS])
            print('  %-16s %-8s n=%-8d p*=0.5: %s | p*=0.85: %s' % (label, v, rs[0.5]['n'], fmt(rs[0.5]), fmt(rs[0.85])))


if __name__ == '__main__':
    main()
