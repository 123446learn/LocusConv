# Core estimates

Run `python -B core_check` from the repository root. Python 3.11 or later is sufficient. For the detailed values at 250 and 500 kb, run `python -B core_check --json`.

The event records come from the all_results and nested_results tables in Electronic_tables.zip. This subset includes all evaluation chromosomes, seeds and half-windows for the eight combinations of count supervision, NB counts, normal regression, the normal map and the distance template. The script counts true positives, calls, reference boundaries and quota hits directly from flags. It checks precision, recall and F1, including the seed-averaged maps. The contrasts average per-fit scores and exclude those averaged maps. The mean effect of a term averages four matched comparisons at fixed settings of the other two terms.

The intensity comparisons use the saved map-level errors. The airline example constructs forecasts from the twelve monthly matrices and the stored coefficients. Each July through December forecast uses the preceding month. The independent refit is available through `check.py --task numbers`.

Point estimates, inference and uncertainty checks use different inputs. For the latter two, see the [repository instructions](../README.md). The source hashes in `CHECKSUMS.json` identify the original analysis package and electronic tables that produced these inputs. `SHA256.json` at the repository root covers the published files.
