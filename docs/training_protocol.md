# Training and optimizer comparison protocol

## Dataset and interfaces

The harness calls `src.data.build_dataset` once per process with `K=8`, default
`num_instances=400`, inclusive city-count range 8–40, instance-disjoint
70/15/15 splits, and data seed 0. The given 100-city matrix is not loaded. The
data builder fits its scaler on training rows only and returns already-scaled
`X_train`, `X_val`, and `X_test` (float64), labels (int64), scaler, and stats.
The harness does not scale them again. Dataset metadata, including per-split
class counts and a test majority-class baseline using the most frequent
training label, is saved in `dataset_info.json`.

`train` constructs `MLP([input_dim] + hidden + [8], activation="relu", l2=0)`;
the default hidden widths are `[64, 64]`. Parameters are initialized from the
run seed and copied before updates. A separate `default_rng(seed)` controls
batch permutations. Every epoch permutes the training indices once, then uses
consecutive batches and retains the final partial batch. Thus matching seeds
give every optimizer the same initialization and examples in the same order.

## Learning-rate sweep

Each optimizer uses the common grid `1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2,
1e-1, 3e-1, 1` (half-decade steps), two sweep seeds 100 and 101, 30 epochs,
and the configured batch size. Sweep training calls `record_test=False`; test
labels and metrics are not evaluated. For each optimizer, select the rate with
the highest mean last-epoch validation accuracy across sweep seeds, breaking
ties by lower mean last-epoch validation loss. A diverged rate is ranked worst.
If any selection is on a grid edge, add a rate one step outward, up to two
extensions. `lr_sweep.csv` contains each sweep record and `best_lr.json` records
the selected rates and grid.

The tuned experiment runs all five optimizers at their selected rates. The
`same_lr` experiment runs all five at 0.01 to show the cost of NOT tuning per
optimizer. Each uses seeds 0 through `S-1` (default 5), 100 epochs, batch size
64, and records test metrics at epoch ends. No early stopping is used: final
metrics always come from the last completed epoch. Optimizer order rotates by
seed. A short warm-up is performed and discarded before measurement. Runs are
sequential in one process.

Only learning rate is tuned. Other optimizer defaults are those in
`src/optimizers.py`: momentum `beta=0.9`; RMSprop `rho=0.9, eps=1e-8`; AdaGrad
`eps=1e-10`; Adam `beta1=0.9, beta2=0.999, eps=1e-8`. SGD has no additional
hyperparameters.

## Timing and metrics

For each mini-batch, `time.perf_counter` measures `loss_and_grads` and
`optimizer.step` separately. Epoch time covers the complete training loop,
including shuffle, index slicing/gather, gradients, and updates. Evaluation,
logging, and file writes happen outside the timed region. Epoch training loss
is the batch loss weighted by batch size; it is the running loss observed
during updates, not a fresh post-epoch evaluation. Validation/test loss and
accuracy are computed after each epoch. Balanced accuracy is the unweighted
mean recall over classes present in that split; absent classes are ignored.
`epochs_to_90pct_final_val_acc` is the first 1-based epoch reaching 90% of the
run's final validation accuracy.

If a batch loss or gradient is non-finite, the run is marked diverged and stops
without raising; recorded histories end at the last usable epoch. The main
summary includes one row per run. The optimizer summary reports means and
sample standard deviations (`ddof=1`) of numeric fields. Each finished run is
written to `raw/`; final main-run parameters are stored in `models/` as NPZ.
Environment metadata includes date, platform, CPU information when available,
Python/NumPy versions, Git hash, and CLI arguments. Console output is copied
to a stage/timestamp log.

## Threats to validity

- One MLP architecture and one generated dataset seed limit generalization.
- Non-learning-rate optimizer hyperparameters remain at hand-coded defaults.
- The sweep uses fewer epochs than the final experiments, so its selected
  learning rate may not be best at the longer horizon.
- Timing is hardware-, load-, and software-dependent; one machine cannot
  establish a general speed ranking.
- Synthetic instances and reference-solver labels may not represent the held
  out 100-city task or real routing workloads.
- Validation and test splits contain instances rather than independent steps;
  examples within each instance are correlated.
