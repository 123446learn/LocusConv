# Equal training budgets for four LocusConv objectives

## Primary comparison and protocol

We matched the schedules for four contact-only objectives, each initialized from the corresponding RPE objective. The previously fitted structural and Pairs + shares strategies share the study design, folds, seeds, block order and optimizer with the additional Pairs and full Poisson fits. The main contrast compares Pairs with full Poisson at the 250 kb half-window using all eligible training blocks. The comparison was defined after examining the earlier results and before scoring the added training strategies. H9 and PP2 come from one study and HeLa from another.

Each of four chromosomes is held out in turn. Chromosomes are 3, 5, 7 and 9 in each target background. For every label budget we use a separate restart, 96 AdamW updates of three blocks, learning rate 0.0003, weight decay 0.01, unit gradient clipping and the final iterate. There are three source folds and seeds 7, 17 and 29. A budget of 10, 30 or 120 Mb selects 4, 12 or 48 entries in a shared nested roster. Each full run uses all eligible roster entries. For Pairs, a zero observed endpoint total forces its incident fitted rates to zero. We solve on the remaining positive feasible support and restore the zeros. Original inputs, measured counts, exposure, structural terms and the normalization for the distribution objective retain their full support. There is no added pseudocount.

## Statistical replay

From the extracted equal_budget directory, use Python with pandas and NumPy. Matplotlib is required for the figure.

    python equal_budget.py --out computed
    python figure11.py --out figures

The score table contains predictions averaged before scoring under mean3 or fixed, with separate seed scores. The four chromosomes receive equal weight. The script verifies observed RPE-initialized model scores against block totals and checks all 37 distances. It calculates log-scale and balanced RMSE over the common blocks using the corresponding pair counts within each chromosome. The separate matrix_rmse column includes all eligible pairs, including the PP2 block outside the balancing calculation. Block-level RMSE means differ from pooled RMSE.

The 36 objective contrasts compare all six pairings across three backgrounds and two scales. The 72 baseline contrasts compare three count objectives against each of four baselines across the same backgrounds and scales. Each family uses 10,000 paired 10 Mb spatial bootstrap draws with random seed 20261215. We center each draw at the observed difference and divide by its bootstrap standard deviation. The 95th percentile of the maximum absolute standardized deviation within each family determines the intervals. These are conditional spatial intervals.

## Training source files

The r22 scripts document the training, locking, scoring, summary and plotting sequence. To make their relative paths portable, the distributed copies refer to the companion LocusConv_tuning/training directory and this English protocol. The diagnostic plotting script embeds the original six color anchors and needs the separately generated prediction lock and the two PP2 plot arrays. The published Figure 11 can be drawn with figure11.py directly from the aggregate tables. source_digests.json records the hashes of the original scripts and design. The packaged statistical replay is independent of those original paths. Training requires the separate RPE checkpoints, code modules and processed inputs. Environment variables include TRANSFER_DIR and SOURCE_ADAPT for the inherited schedule and features, R22_EXPERIMENT for output, MATCHED_SOURCE for frozen models and LOCUS_LEGACY for the core modules. Training should always write to a fresh experiment directory.
