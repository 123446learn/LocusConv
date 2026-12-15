# Frozen networks, target adaptation and normal-state baselines

## Reproduce the tables

Extract Transfer_checks.zip and keep the archive available. In this extracted subdirectory, run the following command. Replace SUBMISSION with the directory holding the archive. Use a new output directory for each run.

```
python recompute.py --submission SUBMISSION --out rerun
```

The calculation uses Python, NumPy and pandas. The supplied tables were produced with Python 3.12.14, NumPy 2.3.5 and pandas 3.0.1. Allow small floating-point differences on other systems. Each of the 21 input tables is verified using inputs.json. These digests apply to archive members, including the compressed bytes for .gz members. The program reads precomputed block counts and error summaries, recomputes scores and spatial intervals, and compares the results against the original mean scores and 36 archived intervals. It requires no network connection, checkpoints or additional inputs.

## How to read the tables

Each row in a contrast table gives the first arm minus its comparator in F1 percentage points. The kb field is the half-window. The two 48-contrast families below have separate coverage. All interval calculations use 10,000 paired spatial resamples conditional on the fitted models and evaluated maps.

| File in results/ | Contents |
|---|---|
| frozen_48.csv | Eight frozen objectives versus the unchanged normal map for each study and scale. Spatial groups span 10 Mb. |
| frozen_48_2p5Mb.csv | The same contrasts with individual 2.5 Mb blocks as resampling units. |
| tuning_36.csv | The original 36 adaptation contrasts. The subset_low and subset_high columns reproduce the archived simultaneous intervals. |
| tuning_48.csv | The original 36 contrasts and 12 additional post hoc contrasts against the unchanged normal map and normal regression. The family48_low and family48_high columns cover all 48. The subset bounds apply separately to the set of 36 or the set of 12 indicated by subset_size. |
| frozen_scores.csv, frozen_by_seed.csv | Means of chromosome scores across individual seeds and their seed-specific components. |
| tuning_scores.csv | Chromosome means from the averaged predictions and the fixed baselines. Includes the unchanged network evaluated by the same averaging rule. |
| matched_errors.csv, matched_errors_by_seed.csv | Frozen matrix errors over the common blocks, overall and by seed. |
| tuning_errors.csv | Corresponding errors from the averaged predictions and fixed baselines. |

The eight objective codes are Off (structural targets), Profiled (Pairs), BinShare (shares), BlockTotal (volume), BlockShape (Pairs + shares), PairTotal (Pairs + volume), Margins (shares + volume) and Poisson (all three). Normal reuses the normal map. Linear is normal regression. Template is a distance template and Fit is a distance calibration using the corresponding target labels. The numeric suffixes indicate the label budget in Mb and all denotes all eligible training blocks. A model without a suffix uses no target fine-tuning. Full is a separate benchmark outside the eight frozen switches.

## Spatial inference

Within each chromosome the group identifier is the integer part of the 2.5 Mb block index divided by four, or the block index itself for the sensitivity check. Each draw samples as many occupied groups as observed, with replacement. Methods, training seeds and scales share the same group weights in each draw. The F1 for a chromosome is twice the sum of true positives divided by total calls plus total references. Each chromosome receives equal weight. The frozen analysis averages the scores of s7, s17 and s29. The tuning analysis scores averaged predictions (mean3). Fixed baselines contribute the same reference to each paired comparison.

The frozen calculations use independent random number streams for H9, PP2 and HeLa with seeds 261615 through 261617 at 10 Mb and 261315 through 261317 at 2.5 Mb. Tuning uses a single stream seeded with 20261215 in PP2, HeLa, H9 order. The chromosome sequence is 3, 5, 7, 9. For each family, divide each centered resampled difference by its bootstrap standard deviation. The 95th percentile of the maximum absolute standardized deviation gives the multiplier for the simultaneous half-widths. Pointwise bounds are the 2.5th and 97.5th percentiles of each resampled contrast. Spatial replicates describe within-map variability. The contrasts reuse predictions and are correlated.

## Error scales and denominators

The three matched errors are raw CPM, log(1 + CPM) and balanced matrix RMSE. They use 253, 257 and 251 common blocks in H9, PP2 and HeLa, respectively. Within each seed and chromosome, pool squared block errors by their own pair counts, then take the square root. Average the resulting chromosome and seed scores with equal weights. Counts in the error tables sum across chromosomes and average across seeds. The balanced calculation uses balanced_pairs. Its retained edges can differ from the unbalanced support (pairs) and between the normal map and predictions.

The full-matrix log error (matrix_rmse) uses n_pairs. PP2 chromosome 9 block 16 contributes 2,960 pairs to the full matrix scores and is absent from both the localization counts and the per-block paired error tables. For PP2 the shared blocks contain 759,174 unbalanced pairs, versus 762,134 in the full matrix score. The matched calculation compares methods on the same blocks without estimating a new calibration.

The score summaries retain shape, distance_pcc, precision, recall, f1, response_spearman, response_top20 and response_rmse alongside the remaining archived metrics. Response scores are averages of the archived chromosome scores. For the unchanged normal predictor the predicted change is constant, so its Spearman correlation is undefined and the corresponding cell is empty. The top-20% statistic for that predictor is the archived tie value of 0.2.
