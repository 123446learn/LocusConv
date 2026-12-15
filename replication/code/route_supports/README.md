# Forecasts on four supports of the same flight network

This retrospective sensitivity analysis uses the monthly count tables underlying Table S2. It requires Python 3.10+ and NumPy. It reads the original submission's Electronic_tables.zip directly, without extracting or downloading files. Run the following command in this folder. Replace the submission path with the directory containing Electronic_tables.zip.

```
python routes.py --submission /path/to/submission --out rerun
```

The program checks all four previously reported calendar-adjusted controls against extensions/flights/held_out.csv after scoring. Floating-point differences in the final decimal places are expected across numerical libraries. All loss comparisons use unrounded terms.

## Supports and information available

The 2013 counts have three origin roles (EWR, JFK, LGA) and 21 destination roles (January's 20 largest destinations and a pooled Other). Each permitted cell denotes a route, including routes with zero observed count. We define nested sets of cells from January alone and use the same sets throughout the year.

| Name | Rule | Cells | Components | Free directions at fixed margins | July–December records inside |
|---|---|---:|---:|---:|---:|
| complete | Retain every cell | 63 | 1 | 40 | 170,618 |
| active | Retain each cell with positive January count | 59 | 1 | 36 | 170,434 |
| top2 | Retain the two highest-count origins for each destination in January | 42 | 1 | 19 | 139,098 |
| top1 | Retain the highest-count origin for each destination in January | 21 | 3 | 0 | 80,413 |

Row order breaks ties. All 24 roles remain active. In the complete support the independent forecast is the outer product of smoothed margins divided by their total. On a restricted support this product can put mass outside the allowed cells. Instead, balance the all-ones table on those cells to the same smoothed margins. This is the maximum-entropy table under the stated constraints. In the forest every destination has degree one, so destination totals alone fix all allowed cells. Both fixed forecasts agree there and the interpolation coefficient is unidentified.

## Fitting and scoring

For each target month use X, the preceding month's counts plus 0.5 per allowed cell. Let H denote the maximum-entropy table from those smoothed margins, and a the ratio of target to preceding calendar days. Equation S7 gives a H (X/H)^beta on allowed cells. The fixed forecasts use beta = 0 (balanced) and 1 (carry). Within each of the three supports with positive pair dimension, fit one scalar beta on [0, 2] for each of three Poisson objectives. Fit on transitions ending in February–June by the same derivative bisection (48 steps unless the optimum occurs at a bound). All fits use the same support-specific training data, calendar adjustment, historical feature and parameter bound. The derivatives use the fitted intensity, its rescaling to the observed total or its projection to the observed margins for poisson, pair_shares and pair respectively. For each fit the derivative is the sum of the inner product of the adjusted intensity minus the observation with log(X/H). We hold beta fixed from July through December. Each test forecast uses the immediately preceding month's observations. The code builds each month's forecasts before loading that month's outcome.

For scoring within each support we restrict observations and predictions to its allowed cells. For a second comparison across supports, we fill excluded cells with the same calendar-adjusted smoothed carry forecast and recompute the decomposition on the full 63 cells. This common evaluation includes every one of the 170,618 July–December records. Comparing the two fixed forecasts changes the route pattern while preserving predicted margins both within the support and across the full table. Actual monthly margins enter the loss calculation after prediction. An observed zero count need not prevent a positive projection at its margins. For every scored decomposition the implementation verifies a positive fitted table on the prescribed cells, relative margin error below 1e-13 and absolute loss additivity error below 1e-7. The inputs and mask generation are shared across all method comparisons.

## Interpretation

On the common evaluation, the maximum-entropy forecast incurred route loss of 107.903, 57.979, 12.050 and 1.109 per 1,000 records as the supports narrowed. Smoothed carry incurred 1.109 throughout. Within the forest, route loss was zero for both, up to rounding. On the complete table, full Poisson fitting gave 1.105, Pairs + shares 1.125 and Pairs 1.212. On the top-two support with excluded cells filled, these losses were 1.280, 1.303 and 1.343. The task illustrates when endpoint totals resolve routes, and how much retaining the previous allocation can matter in one-step prediction. The fitted objectives do not consistently improve on smoothed carry. The supports overlap and cover different traffic. Their degrees of freedom alone cannot explain the relative size of these differences. All forecasts use the same six target months and a single flight network. This is an extension of the existing test, with no new independent test period.

## Files

* inputs.csv identifies the source tables and their SHA-256 hashes.
* supports.csv lists every allowed route by support.
* fits.csv gives the rank, component count, free dimension and forecast coefficient for each model.
* diagnostics.csv checks equality of the two fixed forecasts' airport totals before scoring. It reports the norm of the feature log(X/H) after projection off the column space of the unsigned edge-by-vertex incidence matrix. A zero residual means that this coefficient cannot vary the pair pattern independently of the margins.
* monthly.csv contains 204 month-by-forecast evaluations. Losses are unnormalized sums.
* summary.csv contains 34 pooled evaluations. Each loss is 1,000 times its six-month sum divided by the corresponding number of observed records. Negative differences from carry favor the listed forecast. Within and common refer to the two evaluation rules above.
