"""
Step 7: report figures from the saved result CSVs (no recomputation).

fig0_dial.png            illustration of the dial from the formula p = 2^(-t/h) (no data)
fig1_interval.png        gap (interval) Delta* vs p* (empirical h-hat distribution), overall median with p10-p90 band
fig2_reviews.png         reviews per item over 90 days vs p* (typical item, and mean over items)
fig3_frontier.png        learning (retention gain) per review vs p* for model A (kappa 0) and B (kappa 1; dashed kappa 0.5) in
                         the central scenario, and normalised to each scenario's value at p* = 0.85 (median, 10-90% band)
difficulty_binned.png      binned empirical test: HLR residual at i+1 vs p-hat at i, from results/difficulty_bins.csv
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#d9642a'            # validated pair (CVD dE >= 25)
CENTRAL = dict(h0=3.0, g=1.5, S=90, f_fail=0.7)
P1, P0 = 0.85, 0.50


def style():
    plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': GRID, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': SURFACE})


def axes_style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis='y', color=GRID, lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def pct_axis(ax):
    # targets are shown as percentages, as in the report text
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%d%%' % round(100 * v)))


def mark_assumed(ax, ymax):
    for p, lab in ((P0, '50%'), (P1, '85%')):
        ax.axvline(p, color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.text(p, ymax, ' ' + lab, color=INK2, fontsize=8.5, va='top')


def fig0():
    # illustration from the formula p = 2^(-t/h), not from data: why a higher target means shorter gaps
    x = np.linspace(0, 2.0, 200)
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    axes_style(ax)
    ax.plot(x, 2.0 ** (-x), color=INK, lw=1.8)
    for p, col, lab, pos in ((P1, ORANGE, 'target 85%: ask after\n0.23 half-lives,\n~85 in 100 right', (0.33, 0.92)),
                             (P0, BLUE, 'target 50%: ask after\n1 half-life,\n~50 in 100 right', (1.12, 0.55))):
        t = -np.log2(p)
        ax.plot([t, t], [0, p], color=col, lw=1.2, ls=(0, (3, 2)))
        ax.plot([0, t], [p, p], color=col, lw=1.2, ls=(0, (3, 2)))
        ax.plot([t], [p], 'o', color=col, ms=7, mec=SURFACE, mew=1.3)
        ax.text(pos[0], pos[1], lab, color=col, fontsize=7.5, va='bottom')
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel('Time since the last review (in half-lives)', fontsize=8.5)
    ax.set_ylabel('Chance of remembering', fontsize=8.5)
    ax.set_title('The target sets when the app asks again', loc='left', fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig('figures/fig0_dial.png', dpi=200, facecolor=SURFACE)


def fig1(t):
    o = t[t.group == 'overall'].sort_values('p_star')
    fig, ax = plt.subplots(figsize=(3.6, 2.45))
    axes_style(ax)
    ax.fill_between(o.p_star, o.interval_p10_days, o.interval_p90_days, color=BLUE, alpha=0.18, lw=0)
    ax.plot(o.p_star, o.median_interval_days, color=BLUE, lw=2, marker='o', ms=4, mec=SURFACE, mew=1.2)
    mark_assumed(ax, o.interval_p90_days.max())
    r = o.set_index('p_star')
    ratio = r.loc[P1, 'median_interval_days'] / r.loc[P0, 'median_interval_days']
    ax.text(0.305, 18, 'gap at 85%%:\n%.0f%% of 50%%' % (100 * ratio),
            color=INK2, fontsize=7.5)
    pct_axis(ax)
    ax.set_xlabel('Target recall')
    ax.set_ylabel('Gap before the next review (days)')
    ax.set_title('Gap before the next review', loc='left', fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig('figures/fig1_interval.png', dpi=170, facecolor=SURFACE)


def fig2(t):
    o = t[t.group == 'overall'].sort_values('p_star')
    fig, ax = plt.subplots(figsize=(3.6, 2.45))
    axes_style(ax)
    ax.plot(o.p_star, o.reviews_per_item_90d_typical, color=BLUE, lw=2, marker='o', ms=4, mec=SURFACE, mew=1.2)
    mark_assumed(ax, 8.6)
    pct_axis(ax)
    ax.set_xlabel('Target recall')
    ax.set_ylabel('Reviews per word in 90 days')
    ax.set_title('Workload for a typical word (half-life fixed)', loc='left', fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig('figures/fig2_reviews.png', dpi=170, facecolor=SURFACE)


def fig3(s):
    # learning per review vs target: model A (kappa 0) and model B (kappa 1, the case closest to Ye et al. 2022),
    # with B at kappa 0.5 as a weaker version; central scenario left, all 54 scenarios (normalised at 85%) right
    d = s[(s.model != 'literal_fitted_theta') & (~s.collapsed)]
    c = d[(d.h0 == CENTRAL['h0']) & (d.g == CENTRAL['g']) & (d.S == CENTRAL['S']) & (d.f_fail == CENTRAL['f_fail'])]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax in axes:
        axes_style(ax)
    ax = axes[0]
    a = c[c.kappa == 0].set_index('p_star')['gain_per_review']
    b1 = c[c.kappa == 1.0].set_index('p_star')['gain_per_review']
    b5 = c[c.kappa == 0.5].set_index('p_star')['gain_per_review']
    ax.plot(b5.index, b5, color=ORANGE, lw=1.2, ls=(0, (3, 2)), alpha=0.8)
    ax.plot(a.index, a, color=BLUE, lw=2, marker='o', ms=4, mec=SURFACE, mew=1.2)
    ax.plot(b1.index, b1, color=ORANGE, lw=2, marker='o', ms=4, mec=SURFACE, mew=1.2)
    ax.text(0.665, 0.003, 'A: every correct answer\nteaches the same', color=BLUE, fontsize=8)
    top = max(a.max(), b1.max(), b5.max()) * 1.27
    ax.text(0.305, top * 0.84, 'B: harder reviews teach more\n(dashed: weaker effect)', color=ORANGE, fontsize=8.5,
            bbox=dict(fc=SURFACE, ec='none', alpha=0.85, pad=1.5))
    ax.set_ylim(0, top)
    mark_assumed(ax, top)
    pct_axis(ax)
    ax.set_xlabel('Target recall (= share of right answers)')
    ax.set_ylabel('Learning per review')
    ax.set_title('Central scenario', loc='left', fontsize=10, color=INK)

    ax = axes[1]
    rows = {'A': [], 'B': []}
    for (h0, g, S, f), sub in d.groupby(['h0', 'g', 'S', 'f_fail']):
        for key, k in (('A', 0.0), ('B', 1.0)):
            e = sub[sub.kappa == k].set_index('p_star')['gain_per_review'].dropna()
            if P1 in e.index and e[P1] > 0:
                rows[key].append(e / e[P1])
    top = 0
    for key, col in (('A', BLUE), ('B', ORANGE)):
        m = pd.concat(rows[key], axis=1).sort_index()
        q10, q50, q90 = m.quantile(.1, axis=1), m.median(axis=1), m.quantile(.9, axis=1)
        ax.fill_between(m.index, q10, q90, color=col, alpha=0.16, lw=0)
        ax.plot(m.index, q50, color=col, lw=2, marker='o', ms=4, mec=SURFACE, mew=1.2)
        top = max(top, q90.max())
    top = top * 1.15
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_ylim(0, top)
    ax.text(0.305, top * 0.9, 'A: median and middle 80%% of %d scenarios' % len(rows['A']), color=BLUE, fontsize=8.5,
            bbox=dict(fc=SURFACE, ec='none', alpha=0.85, pad=1.5))
    ax.text(0.305, top * 0.8, 'B: same, %d scenarios' % len(rows['B']), color=ORANGE, fontsize=8.5,
            bbox=dict(fc=SURFACE, ec='none', alpha=0.85, pad=1.5))
    mark_assumed(ax, top)
    pct_axis(ax)
    ax.set_xlabel('Target recall (= share of right answers)')
    ax.set_ylabel('Learning per review (85% = 1)')
    ax.set_title('All scenarios', loc='left', fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig('figures/fig3_frontier.png', dpi=170, facecolor=SURFACE)


def fig_bins(b):
    t = b[b.outcome == 'residual'].reset_index(drop=True)
    names = {'<0.6': '<60', '0.6-0.7': '60-70', '0.7-0.8': '70-80', '0.8-0.9': '80-90',
             '0.9-0.95': '90-95', '0.95-0.99': '95-99', '>=0.99': '99+'}
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    axes_style(ax)
    x = np.arange(len(t))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.errorbar(x, t['mean'], yerr=1.96 * t['se'], color=BLUE, lw=1.5, marker='o', ms=5, mec=SURFACE, mew=1.2,
                capsize=3, elinewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([names.get(l, l) for l in t['bin']], fontsize=7.5)
    ax.set_ylim(-0.12, 0.01)
    ax.text(0.05, -0.027, 'zero = HLR is right on average', color=INK2, fontsize=7.5)
    ax.set_xlabel('Predicted recall at the earlier review (%)', fontsize=8.5)
    ax.set_ylabel('Error at next review\n(observed - predicted)', fontsize=8.5)
    ax.set_title("HLR's error at the next review", loc='left', fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig('figures/difficulty_binned.png', dpi=200, facecolor=SURFACE)


def main():
    style()
    t = pd.read_csv('results/thresholds.csv')
    s = pd.read_csv('results/simulation.csv')
    fig0()
    fig1(t)
    fig2(t)
    fig3(s)
    fig_bins(pd.read_csv('results/difficulty_bins.csv'))
    print('wrote figures/fig0_dial.png, fig1_interval.png, fig2_reviews.png, fig3_frontier.png, difficulty_binned.png')


if __name__ == '__main__':
    main()
