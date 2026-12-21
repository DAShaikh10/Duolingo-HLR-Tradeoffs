# Do Easy Wins Pay Off?

Vocabulary apps have to decide when to show you a word again. Ask early and you will probably get it right, which feels good. Ask late and the review is harder, which may teach you more. The setting behind this choice is the **target recall**: how likely you should still be to remember a word when it comes back.

This project studies what happens when that target rises from 50% to 85%, using [half-life regression](https://github.com/duolingo/halflife-regression) (HLR), the memory model Duolingo published in 2016, and its public review data. It asks how the change affects learning, and how much extra engagement would be needed to justify it.

The full write-up is in [report/half-life-regression-business-value-draft.pdf](report/half-life-regression-business-value-draft.pdf).

## Main findings

![Learning per review for each target recall](figures/fig3_frontier.png)

- **More reviews:** if nothing else changes, words come back about four times as often at 85% as at 50%.
- **Better than 50%:** in the simulation, learners remember more at 85%, and each review is usually at least as efficient.
- **Not always the best target:** if harder reviews teach clearly more, a target of 60–80% teaches more per review. To make up for that, 85% would need about 16% more engagement. The data suggest about 2%.
- **Still open:** Duolingo's data cannot show how much more hard reviews teach. That needs a randomised experiment.

The 50% and 85% targets are hypothetical, the learner settings are assumed, and engagement effects are inferred rather than measured.

## Getting started

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.14 if it is missing.

```bash
git clone https://github.com/DAShaikh10/Duolingo-HLR-Tradeoffs.git
cd Duolingo-HLR-Tradeoffs
uv sync
```

The fitted model weights and result tables are included, so the simulation runs without downloading the dataset:

```bash
uv run python src/simulate.py    # two learner models, 54 scenarios (about 1 min)
uv run python src/breakeven.py   # engagement gain that 85% would need
uv run python src/figures.py     # redraw the figures
```

## Full reproduction

1. Download `settles.acl16.learning_traces.13m.csv.gz` (linked from the [HLR repository](https://github.com/duolingo/halflife-regression)) into `data/`.

2. Fit HLR, then run the analyses that use the review data:

   ```bash
   uv run python src/hlr.py data/settles.acl16.learning_traces.13m.csv.gz
   uv run python src/thresholds.py        # review gaps and workload
   uv run python src/difficulty_test.py   # do harder reviews teach more?
   uv run python src/engagement.py        # success and next-day return
   ```

3. Run the three scripts under [Getting started](#getting-started), then the robustness checks:

   ```bash
   uv run python src/kappa_extended.py        # stronger benefit from hard reviews
   uv run python src/horizon_sensitivity.py   # test after 7 to 365 days (about 5 min)
   uv run python src/monte_carlo.py           # 30 more random seeds (about 35 min)
   uv run python src/monte_carlo_summary.py
   ```

`src/verify_table2.py` compares all eight models with Table 2 of the original paper. It needs each one fitted first; run `uv run python src/hlr.py --help` for the options.

To build the report, install [Tectonic](https://tectonic-typesetting.github.io/) and run `tectonic half-life-regression-business-value-draft.tex` inside `report/`.

## Project structure

```
src/       model, analyses, simulation and figures
results/   fitted weights and result tables
figures/   figures used in the report
report/    LaTeX source and PDF
```

## Credits

HLR and the dataset come from B. Settles and B. Meeder, [A Trainable Spaced Repetition Model for Language Learning](https://aclanthology.org/P16-1174/), ACL 2016. `src/hlr.py` is a Python 3 port of their code.

This is an independent project and is not affiliated with Duolingo.

## Licence

The code is released under the [MIT Licence](LICENSE). `src/hlr.py` is based on Duolingo's code (© 2016 Duolingo Inc.), also under the MIT Licence; the full notice is at the top of that file. The report and figures are not covered by this licence.
