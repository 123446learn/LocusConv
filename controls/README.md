# RPE training-chromosome feature transforms and controls

This directory accompanies Section S10. The seven settings share the same masks, model, three fitting folds, three seeds and 360-step schedules. The six scored RPE chromosomes were used in previous analyses. These are follow-up contrasts. No held-out responses enter a fit.

## Check scores without training data

Run `python -B strict_ci.py` from this directory with NumPy and pandas. The script uses analyse.py in the sibling legacy directory. The standalone archive includes that utility locally. It compares per-block counts with the 252 single-seed records, recalculates F1 and 24 rows of spatial contrasts, and checks intervals.csv and groups.csv. The separate mean3 output evaluates an average map and is excluded from the reported estimands. The unit of resampling is a fixed genomic group within a chromosome. Each draw resamples the same groups for all settings and seeds. The simultaneous family includes all six contrasts within each window and group size. The paper reports pointwise percentile limits for 10 Mb groups.

## What changes during training

* Structure fits profiles and slopes. Pairs adds observed-margin pair loss. Permuted permutes predicted rates before that loss alone, within a block and an exact genomic distance. Observations and structure loss stay in their original order. One assignment per block serves all folds and seeds.
* Equal uses the arithmetic mean of T1 and T2 CPM at the same mean exposure and pair weights in the pair term. NB, NBhalf and NBdouble use a negative binomial loss with dispersion multipliers 1, 0.5 and 2. Coefficients stay fixed.
* Only RPE chromosomes 4 and 11 supply shared track transformations and distance expectations. Each fold uses its own fitting blocks to standardize pair features. Support, library exposure, schedules and loss coefficients remain those of the primary analysis.

## Full computation

The scripts for training and prediction additionally need the original study inputs and CUDA. They cannot train from the score tables. Set LOCUS_LEGACY to the absolute path of the LocusConv legacy folder and CONTACT_STUDY to the frozen study directory with data, INPUTS.json, normal and evaluation. Set C5_ROOT to the directory with data/derived/near_far_benchmark_v1 (normal, row, valid arrays), data/derived/near_far_profile_v1 (chromosome profiles) and reference/near_far_benchmark_v1/raw/protein (track and input summaries for track_ids.json). Set FEATURE_CODE to this directory. Set CHECK_DIR to a new output directory for fits and CHECK_PREDICTIONS to another new directory. Run strict.py separately with positional fold arguments 1, 2 and 3. Then run strict_eval.py and strict_ci.py. Existing prediction locks are read for scoring. The archive does not distribute individual training weights or genomic inputs.
