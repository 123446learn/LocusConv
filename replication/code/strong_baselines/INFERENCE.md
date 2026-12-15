# Minimal prediction and score checks

## From normal inputs to contact rates

Use an unmodified checkout of https://github.com/123446learn/LocusConv at revision 4195002d0b525d003bb98b54f71d985a3ba17e9d. Keep the submission files in a separate directory so that the archived file digests in the checkout continue to match. Start at the repository root with Python 3.12 and NumPy 2.3.5. The output path must be new.

```
python -B verify_release.py
python -B check.py --task demo --backend numpy --output computed/demo
python -B core_check
```

The example uses the first nonempty block of RPE chromosome 22 (block 9, 2,919 pairs) and H9 chromosome 21 (block 5, 2,294 pairs). See demo/sources.json for input provenance. Nine Pairs + shares fits yield fold-averaged rates for each of three seeds and an overall mean. The inference check compares 20,852 values against stored CPU predictions. The absolute tolerance is 2e-7 and relative tolerance is 2e-5. Expected fields in computed/demo/report.json are success = true and outside_tolerance = 0 in each inference output.

The separate core_check command reconstructs summary scores from event tables. At 250 kb the mean effects of adding Pairs are +3.7990 F1 points in RPE and +4.1188 in H9. The example covers 5,213 contacts. Whole-chromosome training requires the separately archived features, checkpoints and training data.

## Reconstruct the training block list

Run python rpe_selection.py from this folder. Its input is the fixed 46-block panel drawn from normal-state data across quartiles of seven features, with 23 blocks per chromosome. It reproduces the two historical filters, prints the reason for each removal and checks Table S11. A neighbor differs by one 2.5 Mb block in genomic position. A retained block enters two of the three fits. The withheld groups have at least 5 Mb of intervening sequence. These coordinates do not select evaluation blocks.

## Recover the comparison tables

The submission's Transfer_checks.zip provides the scores used for the expanded analysis. Its REPLAY_NEW.md and the local README.md describe the scripts and files. The normal-input inference example and the statistical reanalysis can be checked independently.
