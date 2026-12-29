# Simulation study

Synthetic patients for whom the true region–gene interactions are known. The experiment asks when
selecting *k* genes per region helps prediction, and whether the selected genes are the true ones. No
patient data are involved.

| Setting | Paper | Structure |
|---|---|---|
| matched | Section 4 | 106 genes; one of six image states per region; each state makes one gene relevant |
| general | Appendix A | 40 genes; two states and separate genes per region; optional additive signal |

**One network.** `model.py` is the network of `sprig.models` written in JAX, so that many repetitions can be trained in
one program. `tests/test_simulation.py` copies the weights and checks that both versions give the same output.
Only the input sizes, the
unweighted loss, and the training settings (learning rate, batch size, and number of steps) differ from BraTS.

```bash
pip install -e ".[simulation]"
python simulation/run.py matched      # hours on four CPU cores; --n 4000 runs one sample size
python simulation/run.py general
python simulation/run.py retrain      # five models at N = 4,000 a second time, and the maps of the case study
python simulation/summary.py          # means and paired differences, from results/
python simulation/analyze_maps.py     # does selection frequency identify true pairs?
python simulation/figures.py          # figures of the paper, from results/
```

`run.py` overwrites `results/`; use `--results DIR` to keep the published files.

| File | Content |
|---|---|
| `settings.py` | generation of the patients |
| `model.py` | network, selection rules, warm start, and training |
| `benchmark.py` | all models on the same repetitions, linear baselines, and recovery metrics |
| `run.py` | conditions, seeds, and hyperparameters of the paper |
| `PLAN.md` | plans that were fixed before the final runs, with the pilot history |

`results/*.csv` has one row per repetition and model: test AUC, validation loss, `precision` (share of
true genes among the largest weights), `mass` (weight on true genes), `recall` (share of true genes in
the support), and `support` (genes with nonzero weight). The `.npz` files hold the weights that
`analyze_maps.py` and the case study read.

## Reproducibility

The stored results come from the script version of this code. Both versions define the same network and use the same
random numbers: after 200 training steps, the validation loss and the test outputs agreed up to rounding for every kind of
model. Ties in the oracle score are now counted as one half, which changes its AUC by less than 0.0005.

**Single repetitions of the sparse models do not reproduce exactly.** Rounding differences early in training decide which
genes are selected, and they grow over the 1,500 steps. Another computer, another JAX version, or a rewritten
expression is enough. `retrained_n4000.csv` holds a second training of five models with the same data and random keys
on another computer. The mean test AUC over 20 repetitions was

| Model | `matched_n4000.csv` (tables of the paper) | `retrained_n4000.csv` |
|---|---|---|
| Top-5 | 0.800 | 0.793 |
| Top-40 | 0.844 | 0.857 |
| Top-5 warm start | 0.873 | 0.870 |
| Neural concat | 0.788 | 0.788 |
| Random-5 | 0.775 | 0.778 |

The gain of Top-5 over Neural concat was 0.012 (95% CI, 0.002 to 0.022) in the first training and 0.005 (−0.006 to
0.015) in the second, so it is not robust. The case study shows repetitions of the second training.
