# Plans of the simulation study

The plans are kept as they were written before the runs they describe, apart from file names. The first defines the data
of the matched setting, which did not change afterwards. Its models and hyperparameters were replaced by those of the
second, and all results in `results/` come from the second and third. Top-5 became the representative model after
the BraTS results and the simulation results of the second plan were known.

"Hybrid C" is the earlier name of SPRIG, and "MLP concat" an earlier version of Neural concat. The general setting, called
`run.py` in the first plan, is now `run.py general`, and the matched setting is `run.py matched`.

## 1. Matched setting (fixed before the first final run)

Purpose: test Hybrid C Top-k where its assumptions hold. (i) Few relevant genes among many (G = 106, as in
the BraTS input). (ii) Which gene matters depends on the patient's image in each region. (iii) The same image
state points to the same gene in every region, which is what the shared projections W_q, W_k, V assume.

Design: 3 regions, 6 image states with orthogonal codes, 1 relevant gene per state, no additive signal.

Pilot history (seed 31337, 3-4 repetitions, N = 4,000 unless stated)
1. 6 states, 2 genes per state; also at N = 16,000
2. 12 states, 1 gene: too hard, no model beat the linear baseline
3. 6 states, 2 genes, separate codes and genes per region: run stopped by a time limit, no result seen
4. 4 states, 2 genes
5. 4 states, 1 gene
6. 6 states, 1 gene  <- chosen: all attention variants learn it, and the linear part of the signal is smaller than in 5
In the pilots Top-5 did not beat dense attention in AUC in designs 4 and 5 and tied with it in 6.

Tuning: learning rate {5e-4, 2e-3, 5e-3} x dropout {.2, .5} for every model separately, lowest mean
validation loss in the pilot repetitions (N = 4,000). Concat LR: C in {.01, .1, 1, 10} by validation loss in every repetition.

Final run: seed 4052026, 20 repetitions, N in {60, 250, 1000, 4000, 16000}, 2,000 test patients.
Primary comparisons at N = 4,000 (paired, 95% CI), test AUC of Top-5 minus
  a. Concat LR   b. MLP concat   c. Random-5   d. All (Softmax)   e. All cut to its 5 largest weights per region
Known from tuning, before the final run: with dropout .5, dense attention improved most (pilot AUC .908 against .821
for Top-5 and .885 for warm-started Top-5). We therefore expect Top-5 to lose comparison d. The design was not changed.

Selected (learning rate, dropout): Random-5 (5e-4, .2); Entmax-1.5, Top-5, Top-40 (5e-3, .5); all others (2e-3, .5).

All results are reported, whichever way they turn out. The earlier, general setting (run.py) stays in the paper as an appendix.

## 2. One network for the simulation and BraTS (fixed before the final run, 2026-12-27)

The user decided to use one network in both parts, because the BraTS network did not learn the interactions of the
matched setting, while the first simulation used a simplified network.

Choice of the network, on pilot data only (matched setting, seed 31337, N = 4,000, 2-3 repetitions, no BraTS data).
Criterion: validation loss. Dense attention unless stated, dropout .45, weight decay .01 as on BraTS. AUC in brackets.
- single-layer tokens, lambda starts at .95                                      .597 (.79, learned in 1 of 3)
- the same, lambda starts at .5                                                  .619 (2 repetitions)
- the same as the first, 4,000 instead of 1,500 steps                            .582 (.79)
- the same as the first, no pair bias / linear messages                          .578 (.79) / .617 (.73)
- the same as the first, original features directly into the classifier           .455 (.86)   <- chosen; Top-40 .467 (.86)
- the chosen one, linear messages / no pair bias / lambda starts at .5           .536 / .519 / .578
Learning rate .005 instead of .002 was worse in the first configuration (.613, Top-40 .618).
Three changes to the BraTS network are therefore needed: tokens, start of lambda, and the original-feature branches.

Training: all SPRIG variants use one setting (learning rate .002, dropout .45, weight decay .01, 1,500 steps). Neural concat
(the same network without messages) was tuned separately over learning rate {.0005, .002, .005} x dropout {.2, .45}:
.0005 and .2 had the lowest validation loss. Concat LR: C in {.01, .1, 1, 10} by validation loss in every repetition.
Warm start: unchanged (all genes until 20% of the steps, geometric decrease to k until 60%).

Final run: data design unchanged (seed 4052026). N = 4,000: 20 repetitions, all models. N = 60, 250, 1,000, 16,000: 10
repetitions of the main models. 2,000 test patients.
Primary comparisons at N = 4,000 (paired, 95% CI), test AUC of Top-40 minus
  a. Concat LR   b. Neural concat   c. Random-40   d. All (Softmax)
Secondary: the same for Top-5, warm starts, recovery of the true genes.
Expectation: Top-40 above a-c, not above d. All results are reported, whichever way they turn out.

## 3. Addition (2026-12-28, written before these runs): Top-5 becomes the representative configuration
The user changed the representative model from Top-40 to Top-5 after the BraTS results were known. The simulation results above already existed.
Added, with the same settings and random seeds: Random-5 at N = 60, 250, 1,000, 16,000 (matched setting); Top-2, Random-2, and Top-2 warm start
in the general setting (2 of 40 genes = 5.0%, as 5 of 106 = 4.7%); case study with the Top-5 repetitions of highest and lowest recall. If several
repetitions share the lowest recall, the first one is taken. All results are reported. Nothing is tuned or removed.

Result notes (same day): run in this environment, the 20 Top-5 repetitions did not reproduce the stored ones one by one (mean AUC 0.793 against 0.800), so
run.py retrain trains Top-5, Top-5 warm start, Top-40, Neural concat, and Random-5 again (results/retrained_n4000.csv). This check was added after the difference was seen.
The gain of Top-5 over Neural concat did not hold in it (0.005; -0.006 to 0.015). The case study uses the repetitions of the second training. All other tables use the stored results.
