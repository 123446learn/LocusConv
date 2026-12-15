# LocusConv

Reproduction code for *Decomposing Poisson supervision on count graphs for chromatin boundary localization*.

Which part of a contact count helps locate a boundary? We distinguish the choice of partners, the share of contacts at each endpoint and the total number of contacts in a block. Eight training objectives switch these terms on and off while keeping the encoder and structural targets fixed. A second example applies the same decomposition to a directed graph of airline routes.

## Transfer, target adaptation and count graphs

[Reproduce the transfer and graph analyses](replication/README.md) from packaged score tables. This includes frozen and adapted normal-state comparisons, the graph examples, airline forecasts, standalone plotting code and the training sources.

    python -B replication/check_transfer.py --out computed/transfer

## Verify the main results

Run these commands from the repository root. Python 3.11 or later is enough for the first two commands. They work offline and do not write output files.

```bash
python -B verify_release.py
python -B core_check
```

The second command counts hits from 303,144 event rows, reconstructs 924 score rows across 11 chromosomes and two window sizes, and evaluates six months of flight forecasts with the reported coefficients. Add `--json` for the estimates. The expected results include the following values.

| Comparison | Result |
| --- | ---: |
| Mean change in exact F1 when adding pair supervision, RPE, 250 kb | +3.7990 percentage points |
| Same contrast, H9, 250 kb | +4.1188 percentage points |
| H9 exact F1, normal regression / distance template / pairs + shares | 0.4081 / 0.3767 / 0.3510 |
| Route loss per 1,000 records, independence / carry-forward at fixed margins | 107.903 / 1.109 |
| Reduction in volume loss after month-length adjustment | 85.1% |

The first two rows compare training objectives within one architecture. The third compares predictors in a second study.

## Predict contacts

Use Python 3.12 in a fresh environment. For a NumPy-only demonstration, install the minimal dependencies. For all later commands, install the full dependencies in a separate environment. A CPU build of PyTorch 2.11.0 works. Every run that accepts an output directory expects a new path.

```bash
python -m pip install -r requirements-minimal.txt
python -B check.py --task demo --backend numpy --output "computed/numpy"
```

For PyTorch inference, the graph checks and the independent flight fit, run the following commands in the full environment.

```bash
python -m pip install -r requirements.txt
python -B tests/test_integrity.py
python -B check.py --task all --backend torch --output "computed/cpu"
python -B predict.py demo/H9_chr21.npz "computed/h9.npz" --backend torch
```

The example uses the first supported 100-bin block of RPE chromosome 22 and H9 chromosome 21 in coordinate order. The inputs contain normal-state features. Nine frozen pairs + shares fits predict 2,919 and 2,294 contact pairs. For each seed, predictions are averaged across three folds in rate space. The output stores zero-based endpoint indices `pp`, rates for seeds `s7`, `s17` and `s29`, and their mean `mean3`. Rates are contacts per million per pair.

`predict.py` reads the normal inputs and parameters. `check.py` compares all 20,852 output values with an independent reference from full-chromosome CPU inference. The tolerance is 2e−7 plus 2e−5 times the absolute reference value. Reports include exact agreement and numerical errors. For a separate GPU run, use `--task demo --backend cuda` with a compatible PyTorch build.

## Recompute uncertainty and transfer comparisons

The next commands use the supplied electronic tables. They need the full environment and no training checkpoints.

```bash
python -B replay_intervals.py --output "computed/intervals"
python -B check.py --task transfer --tables Electronic_tables.zip --output "computed/transfer"
python -B revision/extra_figures.py "computed/transfer" "computed/figures"
```

The interval command runs the original analysis in `legacy/nested_effects.py`. It resamples spatial groups within each chromosome 10,000 times and compares the 11 reconstructed tables against the archive. The 432 conditional effects and 108 mean effects include pointwise and simultaneous intervals. The transfer command checks graph dimensions, numerical projections, gradients, chronological forecasts, matched settings and chromosome omissions. The final command renders Figures S1 and S3.

## RPE training-chromosome controls

[Download the scores and code](RPE_controls.zip) or inspect [the protocol](controls/README.md), [mean scores](controls/strict/means.csv) and [paired spatial intervals](controls/strict/intervals.csv). Extract the archive and run `python -B strict_ci.py` next to its README to check the single-seed F1 estimates and 10,000-draw contrasts without weights. This follow-up refits normal transforms on chromosomes 4 and 11. It includes distance-matched shuffling, equal library rates and two dispersion changes.

## Sensitivity analyses (Section S9)

[Sensitivity_checks.zip](Sensitivity_checks.zip) contains the new analysis scripts, scores, block and event counts, numerical checks and fixed genomic windows. Training logs identify the 27 two-scale CNN fits by checksums. Full training data, model parameters and chromosome-level inputs are held separately. The archive is independent of the main checks above.

### Quick verification

From the repository root, use Python 3.11 or later. Extract the checks into a fresh folder. No weights or downloads are needed for the score checks.

```bash
python -B verify_release.py
python -m zipfile -e Sensitivity_checks.zip sensitivity
python -B sensitivity/verify_scores.py
```

This checks 264 two-scale scores including display ensembles and 2,268 scores for the input-depth experiment. Tables S14 and S15 average chromosome-by-seed scores after averaging rates across folds. The extra ensemble scores do not enter either table.

### Recreate the tables, spatial intervals and figure

Use the repository environment in requirements.txt. Run these commands in a working copy. The last command uses the two windows supplied in the archive and the drawing utilities in legacy.

```bash
python -B sensitivity/results.py
python -B sensitivity/cnn_intervals.py
python -B sensitivity/transport.py Electronic_tables.zip
python -B sensitivity/figure.py
```

| Analysis | Inputs and outputs inside sensitivity | Check |
| --- | --- | --- |
| S9.1, transport | transport.csv | Normalized KL and Poisson pair loss agree to numerical precision on 48 forecasts and one toy table. |
| S9.2, Table S14 | cnn/scores.csv, cnn/blocks.csv, S14.csv, cnn_intervals.csv, cnn_groups.csv | At 250 kb, adding pairs to structural training gives +3.57 F1 points in RPE and +3.70 in H9. |
| S9.3, Table S15 | depth_scores.csv, draws.csv, depth_draws.csv, S15.csv | At 250 kb, pairs gain 2.16 points on average across 20 thinnings of C5. Adding shares changes F1 by −1.30 points. |
| Fig. S4 | cnn/RPE_panel.npz, cnn/H9_panel.npz, cnn_seed.csv, depth_draws.csv | figure.py writes Figure_S4.pdf and Figure_S4.png. |

The CNN intervals reuse legacy/analyse.py with the same random streams as the factorial analysis. The procedure draws spatial groups within each chromosome 10,000 times. It uses matched counts across all methods and seeds, with 10 Mb groups and a second analysis using 2.5 Mb groups. Each simultaneous interval family covers the two successive contrasts within one study, half-window and group size. The thinning SD describes repeated draws of one RPE library.

See the extracted README.md for the archive layout and requirements for full training or inference. The original electronic tables and the two examples are unchanged.

Browse [the code](sensitivity_code/) or [the result tables](sensitivity_results/) directly. Use the archive for computation because it also includes the required block counts and figure inputs.

## What the files contain

| File | Purpose |
| --- | --- |
| [revision/count_graph.py](revision/count_graph.py) | Decomposition on undirected and directed count graphs |
| [legacy/model.py](legacy/model.py) | LocusConv and the shared contact and profile heads |
| [legacy/poisson_fit.py](legacy/poisson_fit.py) and [legacy/nested_fit.py](legacy/nested_fit.py) | Poisson objectives and training controls, with study-specific input dependencies |
| [demo/sources.json](demo/sources.json) | Example selection, seeds, folds and hashes |
| [Electronic_tables.zip](Electronic_tables.zip) | Article tables, including events, errors, summary statistics and the method key |
| [SOURCES.md](SOURCES.md) | Data provenance, package versions, method names and limits of the archive |
| [core_check](core_check/) | Standard-library checks of the reported point estimates |

The public inputs support the examples and analyses above. Full retraining or de novo inference on every reported chromosome would also require the complete processed training data and weight archive held by the authors. The two examples contain the parameter sets used for those examples. The electronic tables allow reconstruction of the reported comparisons across all study chromosomes.

Keep Python assertions enabled and preserve line endings. The checks return a nonzero status on failure. The packages are installed separately from the offline analyses.
