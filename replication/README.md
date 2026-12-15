# Transfer, graph and airline checks

From the repository root, run the command below. It uses Python 3.12 with NumPy, SciPy, pandas and Matplotlib. It reads the existing Electronic_tables.zip next to the repository README and the statistical archive here. No network connection or model checkpoint is needed for these checks.

    python -B replication/check_transfer.py --out computed/transfer

Use a fresh output path. The script verifies the packaged data and recomputes conditional supervision effects, transfer statistics, graph examples, airline forecasts and adaptation comparisons. It also redraws the count graph and transfer figures. Source files under code/ mirror the scripts in the archive. The command extracts the archive into the new output directory, where the scripts can find their inputs.

## Four objectives at matched budgets

[Matched-budget protocol](code/equal_budget/BUDGET.md) and [replay](code/equal_budget/equal_budget.py) cover the 36 training-strategy comparisons and 72 strong-baseline comparisons. Table 6 uses the 72-comparison family. With all eligible labels in PP2 and a 250 kb half-window, Pairs + shares gained 4.63 points against distance calibration (0.45 to 8.80) and 2.49 points against the normal map (−1.66 to 6.64). Figure 11 uses the 36 objective contrasts. The figure and the two sets of intervals can be regenerated from the statistical archive. The reproduction command uses aggregate tables. It does not train any network. The training sources under code/equal_budget/ refer to the LocusConv_tuning/training sources inside the archive.

## Comparisons

* strong_baselines/results/frozen_48.csv compares eight fixed objectives with the original target map. All 48 F1 differences favor the map. The simultaneous upper bounds are negative for 38 comparisons. They share chromosomes, models and calls.
* strong_baselines/results/tuning_48.csv describes an earlier, narrower comparison family using the same ensemble scores. With all eligible training labels in PP2, Pairs + shares improved F1 by 4.63 points over distance calibration at 250 kb. The simultaneous interval across this family is 0.53 to 8.73 points. The difference from the normal map is 2.49 points with an interval of −1.59 to 6.56. The original 36-comparison intervals are stored separately.
* graph_examples/forecasts.csv records expected count losses for 13 graph and readout designs under three signal regimes. The six nontrivial designs compare a pooled mean with group means. Their score differences come from the pair term.
* route_supports/summary.csv distinguishes the full table (common) from the retained routes (within). All four route sets share the same months and network.

## Scope

The statistical archive contains aggregate scores, error summaries and resampling code. Model weights, raw contact arrays, per-event locations, internal logs and source archives are outside this subset. The separate training/ and code/equal_budget/ source files document how the archived scores were produced. Full training requires the processed source and target features, compatible reference modules, data layouts and checkpoints described in the article. The example at the repository root supports inference on 5,213 contacts. Use a separate output directory for each command.
