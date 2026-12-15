# Conditional supervision, input settings and target adaptation

## Offline verification

Keep Electronic_tables.zip and Transfer_checks.zip together. Extract the conditional folder from Transfer_checks.zip, keeping the two original archives. In the extracted folder run

    python recompute.py --submission "/path/to/the/two/archives" --out results

The script reads named CSV members directly from each archive. It compares the recomputed values with any tables already present in the output folder, or writes them to a new folder. Choose another output folder to regenerate the tables from scratch. The verification run used Python 3.12.14, NumPy 2.3.5 and pandas 3.0.1. No network, training data, model checkpoints or GPU are required. Do not disable Python assertions with -O.

The inputs are recorded evaluation counts and errors. The script reconstructs F1 from block counts and checks the reference scores. It also checks the reported matrix RMSE against matrix MSE and, wherever coverage agrees, against the squared residuals aggregated by block. It does not refit networks or call boundaries from primary measurements.

## Estimands

For frozen prediction, compute F1 as 2 times exact hits divided by predicted plus observed calls on each chromosome for each seed. Average over seeds 7, 17 and 29 and over chromosomes with equal weight. The model terms in the score archives have the following meanings.

| Archive name | Count supervision added to structure |
| --- | --- |
| Off | None |
| Profiled | Pairs |
| BinShare | Shares |
| BlockShape | Pairs + shares |
| BlockTotal | Total |
| PairTotal | Pairs + total |
| Margins | Shares + total |
| Poisson | All three terms |

The mean effect of Pairs averages Profiled minus Off, BlockShape minus BinShare, PairTotal minus BlockTotal and Poisson minus Margins. BlockShape minus Poisson holds Pairs and shares on and removes total supervision. These are separate questions. All F1 effect sizes and their intervals are in percentage points. F1 scores are fractions. The kb field identifies the insulation half-window.

## Output tables

| File | Comparison and interval family |
| --- | --- |
| six_track.csv | Full six-track benchmark. Simultaneous intervals use three mean effects or twelve conditional contrasts per study and half-window. The omission of total supervision reverses the direction of the corresponding archived addition contrast. |
| chromosome_checks.csv | Six-track benchmark with equal chromosome weights, each evaluation chromosome in isolation, one chromosome omitted at a time, and pooled counts per model and seed. No network was retrained for these summaries. |
| h9_common_blocks.csv | Shared H9 block IDs, evaluable center counts and reference boundary counts on chromosomes 3, 5, 7 and 9. The script requires agreement across all three input settings. |
| h9_inputs.csv | Mean effect of Pairs on 253 common H9 blocks. The six-track reference retains tracks in both stages. The other settings withhold them at inference or throughout. The pointwise interval is available for each estimate. Columns sim_low and sim_high cover the three H9 settings together per half-window, a different family from the three backgrounds in the original transfer figure. |
| h9_differences.csv | Difference between mean effects of Pairs, first minus second input setting. Simultaneous intervals cover three pairwise differences per half-window. A contrast here measures a change in the gain attributable to Pairs. |
| total_effects.csv | Contact-only RPE training and frozen transfer. Columns sim_low and sim_high cover three backgrounds per half-window. Columns six_low and six_high cover both half-windows jointly across the three backgrounds. Columns point_low and point_high reproduce the individual intervals in matched/effects.csv. |
| seed_errors.csv | Full Poisson versus Pairs + shares (ps). The error difference is ps minus Poisson. Matrix RMSE on ln(1 + CPM) is averaged across chromosomes within each seed and then across seeds. The matrix comparison is the same at both half-windows. |
| tuning.csv | Ensemble prediction with target labels. Simultaneous intervals cover 36 contrasts, including the full-coverage comparisons against frozen transfer, calibration on the same labels, the fixed template and the fine-tuned structure model. Both pretraining and fine-tuning vary in the comparison of supervision strategies. |

For matrix scores in PP2, chromosome 9 includes 133,101 pairs. Block 16 lacks a usable balanced reference. Its 2,960 pairs contribute to the matrix score, but the local error records and structural evaluation omit that block. Consequently the PP2 chromosome 9 matrix RMSE check uses the recorded full-support MSE. The other chromosomes also admit reconstruction from the block-level error records.

## Spatial uncertainty

The new conditional families, H9 input comparisons, chromosome omissions and pooled estimates are exploratory sensitivity analyses. The uncertainty describes variability within the observed maps with the fitted predictors held fixed. Chromosomes, seeds, blocks and backgrounds are not biological replicates. H9 and PP2 belong to one study.

For each evaluation chromosome, divide the zero-based 2.5 Mb block index by four and take its integer part. Resample the observed 10 Mb groups with replacement 10,000 times. Each draw uses the same group counts across models, seeds, aligned input conditions and half-windows. Use NumPy default_rng and multinomial draws, with chromosome labels sorted as strings. The full six-track analyses use seeds 261613 and 261614 in RPE and H9. The transfer analyses use separate streams for H9, PP2 and HeLa with seeds 261615, 261616 and 261617. The matched H9 input analyses share seed 261615.

Pointwise limits are the 2.5th and 97.5th percentiles of the replicates. For each simultaneous family of frozen scores, take the 95th percentile of the maximum absolute deviation from the observed contrast across the family. Add and subtract that common half-width from each observed contrast.

Target adaptation uses the mean predicted map over folds and seeds before calling boundaries. The script draws group multiplicities with seed 20261215 in PP2, HeLa and H9 order and reconstructs the ensemble F1 scores from recorded calls. Each centered contrast is divided by its bootstrap standard deviation before taking the maximum absolute deviation over 36 contrasts. The common 95th percentile is multiplied by each contrast's own standard deviation to recover a half-width in F1 points. The resulting bounds are checked against LocusConv_tuning/intervals.csv.
