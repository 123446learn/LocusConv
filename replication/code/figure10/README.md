# Figure 10. Pair supervision and frozen transfer

Run from this folder with Python 3.11, NumPy, pandas and Matplotlib. The supplied figure was rendered with NumPy 2.3.5, pandas 3.0.1 and Matplotlib 3.11.2. The script uses Arial where installed and falls back to DejaVu Sans.

```
python figure10.py --submission /path/to/submission --out figures
```

The submission directory must contain `Transfer_checks.zip`. The program reads seven CSV members directly from the archive. It produces a 492 × 215 pt vector PDF, a 600 dpi PNG and a 145 dpi preview. All three files have the stem `Figure_10`. No training data, model checkpoints or network access are required.

## Panel A

All estimates use a 250 kb half-window. Each gain is the mean change in exact-bin F1, in percentage points, when adding Pairs to four settings. These are structure alone, shares, total, and shares plus total. The code checks the mean contrast for squares and circles against the archived calls, true positives and reference counts in `scores.csv` and `matched/scores.csv`, as well as the corresponding `means.csv` tables.

- Diamond. The six-track H9 reference uses the same 253 blocks as the two other H9 settings. The estimate and pointwise 95% interval come from the Six tracks row of `conditional/results/h9_inputs.csv`.
- Squares. Tracks were withheld at transfer. Values come from `joint.csv`.
- Circles. Contact inputs were used throughout. Values come from `matched/joint.csv`.

For squares and circles, each setting has its own simultaneous 95% spatial intervals over the three backgrounds. The figure displays the archived limits from 10,000 resamples with 10 Mb groups. The plotting script checks the estimates and draws the existing intervals.

## Panel B

All rows use the contact-only setting. Each entry is the mean exact-bin F1 from `matched/means.csv`, checked against `matched/scores.csv`. The code computes F1 for each chromosome and seed before averaging. It excludes rows flagged `mean3`, which were scored after combining predictions. Direct normal-map and distance-template predictions are fixed. The eight combinations of Pairs, shares and total appear alongside the negative binomial (NB) reference. The second group comprises the three normal-state baselines.

Each column highlights the largest unrounded F1 in each group in bold, teal for frozen networks and blue for normal-state baselines. These are descriptive maxima across the displayed models. Highlighting does not imply statistical separation.

