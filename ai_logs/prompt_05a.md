# Prompt 05a

Date: 13/12/2026
Person: Mahiru Welikala
Tool: Codex CLI (model - GPT-6-Luna)
Commit: Prompt 05: training harness, LR sweep and optimizer experiments (AI-generated with Codex CLI, model GPT-6-Luna)

CONTEXT FOR THIS SESSION (fresh session, no memory of earlier work)

- Project: PUSL2099 C1 group coursework (Algorithms for Machine Learning). A NumPy MLP decision block chooses the next city (one of the K=8 nearest unvisited candidates) in a TSP-style routing task. We compare FIVE hand-written optimizers (SGD, SGD with Momentum, RMSprop, AdaGrad, Adam) under identical epochs, batch size and initial weights, and measure final accuracy, training-loss convergence and training time per epoch. This task builds the training harness and prepares the experiments.
- First run git branch --show-current. You must be on branch "feature/training". If not, stop and tell me.
- Check that earlier work is merged in: src/data.py, src/solvers.py, src/mlp.py, src/optimizers.py, docs/data_contract.md, docs/mlp_math.md and docs/optimizers_math.md must exist and contain real implementations, not stubs. If anything is missing or a stub, STOP and tell me.
- Read README.md, AI_LOG.md, requirements.txt, the three docs above, and the public functions of src/data.py, src/mlp.py and src/optimizers.py. Summarize in a few lines the REAL signatures and return structures you will use. Where this prompt names an API, it is what I expect; the code and docs are the truth. If they differ, use the code and tell me.
- You may ONLY create or edit: src/train.py, tests/test_train.py, docs/training_protocol.md, and files generated under results/. Do NOT edit src/data.py, src/solvers.py, src/mlp.py, src/optimizers.py, other tests, AI_LOG.md, README.md, requirements.txt or .gitignore. If you find a bug or interface mismatch in someone else's module, do NOT fix it: describe it precisely (file, function, what is wrong, suggested fix) and ask me.
- Allowed libraries: NumPy, pandas and the Python standard library. No PyTorch/TensorFlow, no tqdm, no multiprocessing (runs must be sequential so timings are clean). If you need any other dependency, tell me the package name and why; do not add it.
- GIT RULES: stay on feature/training. Do NOT commit and do NOT push. Leave changes uncommitted so I can review and test them. Do not touch main.
- WHERE YOU RUN: tell me at the very start whether you are running on my own computer or in a sandbox. Timing results are only valid from my own machine. If you are in a sandbox, write the code and tests and run only the quick mode there. Either way, do NOT run the full experiment yourself; I will run it in my own terminal (see RUN SEQUENCE).

EXPECTED INTERFACES (verify against the code)

- src/mlp.py: MLP(layer_sizes, activation="relu", l2=0.0); MLP.init_params(seed) -> params dict (keys "W1","b1",...); copy_params(params); MLP.loss_and_grads(X, y, params) -> (loss, grads); MLP.forward(X, params) -> (logits, cache); MLP.loss(logits, y, params); MLP.accuracy(X, y, params). Optimizers update params IN PLACE.
- src/optimizers.py: OPTIMIZER_NAMES = ["sgd","momentum","rmsprop","adagrad","adam"]; get_optimizer(name, params, lr, \*\*hyperparams) -> Optimizer with step(params, grads).
- src/data.py: build_dataset(...) exactly as documented in docs/data_contract.md (split by instance, features standardized with training statistics, feature dimension 34 for K=8, labels in 0..7). The given 100-city instance is TEST-ONLY for the later tour rollout and must NOT be used in any split here.

SPECIFICATION

1. DATA LOADING (src/train.py): write load_training_data(...) that calls build_dataset exactly as the data contract says and returns X_train, y_train, X_val, y_val, X_test, y_test (float64 features, int64 labels) plus metadata (input_dim, K, examples per split, class distribution per split, skipped-example count, scaler file path). Build the data ONCE with a fixed data seed (default 0) and reuse it for every run, so all optimizers see identical data. Do not standardize again (build_dataset already did). Use the defaults recommended in the data contract for the number of instances and the range of n; if it recommends none, choose sensible ones and justify them. Save the metadata to results/dataset_info.json, including the majority-class baseline accuracy on the test split (always predicting the most frequent TRAINING class).
2. TRAIN FUNCTION: train(model_cfg, optimizer_name, optimizer_cfg, data, epochs, batch_size, seed, record_test=True) -> history dict.

- Model: MLP([input_dim] + hidden + [K], activation="relu", l2=0), default hidden = [64, 64] (configurable).
- Initial weights: params0 = model.init_params(seed); params = copy_params(params0). The initial weights depend ONLY on the seed, never on the optimizer, so every optimizer with the same seed starts from identical weights.
- Mini-batch order: use a dedicated np.random.default_rng derived ONLY from the seed (separate from the initialization RNG), with one rng.permutation(N) per epoch; batches are consecutive slices; keep the last partial batch. The order depends only on the seed, so all optimizers see identical batches.
- Optimizer: get_optimizer(optimizer_name, params, lr, \*\*other_hyperparameters); only lr is tuned; all other hyperparameters stay at the defaults in src/optimizers.py (document them).
- Per batch: time model.loss_and_grads (grad_time) and optimizer.step (update_time) separately with time.perf_counter; accumulate per epoch.
- Epoch time = wall-clock of the whole mini-batch loop (shuffle, batch gather, gradient, update). Evaluation, logging and file writing are NOT inside the timed region. Also record grad_time and update_time per epoch.
- At the end of each epoch (outside the timed region) record: train_loss (mean over the epoch's mini-batches, weighted by batch size; state that this is the running loss during the epoch), val_loss, val_acc, and, only if record_test is True, test_loss and test_acc. Also record val_bal_acc and, only if record_test is True, test_bal_acc. Balanced accuracy = the mean over the classes PRESENT in that split's labels of the per-class recall (classes that do not occur in the split are ignored; the test split may lack some classes). Compute it with NumPy from the predictions. Epoch numbers start at 1.
- No early stopping and no best-epoch selection: all "final" metrics are from the LAST epoch.
- Divergence: if a batch loss is NaN or inf, stop that run, set diverged=True and diverged_epoch, keep the history up to that point, and do not raise.
- Return a JSON-serializable dict with the configuration (optimizer, lr, seed, batch_size, epochs, layer sizes, other hyperparameters, data seed, diverged) and the per-epoch lists. Also support saving the final params to an .npz file, and a load_model helper that returns the params.

3. EXPERIMENT PROTOCOL
   a. Learning-rate sweep (validation only): one COMMON logarithmic grid for all optimizers, 1e-4 to 1 in half-decade steps (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1). Sweep seeds 100 and 101 (different from the final seeds), sweep epochs 30, same batch size. Run with record*test=False, so the test set is never evaluated during the sweep. Selection score = mean final-epoch validation accuracy over the sweep seeds; tie-break = lower mean final validation loss; a diverged run counts as the worst possible. If the best learning rate is at an edge of the grid, extend the grid by one step in that direction (at most 2 extensions) and report that you did. Save every sweep run to results/lr_sweep.csv (optimizer, lr, seed, final_val_acc, final_val_loss, diverged) and the chosen learning rates to results/best_lr.json.
   b. Main experiment ("tuned"): each of the 5 optimizers x seeds 0..S-1 (default S=5) at its selected learning rate, default 100 epochs, batch size 64, record_test=True.
   c. Secondary experiment ("same_lr"): all 5 optimizers at the same learning rate 0.01, same seeds and epochs. State clearly in the code and docs that this shows the cost of NOT tuning per optimizer.
   d. Timing hygiene: run everything sequentially in one process; do one short untimed warm-up run first and discard it; rotate the optimizer order per seed (seed i starts with optimizer i mod 5) so no optimizer is always run first or last.
   e. After the tuned experiment write results/best_config.json: the optimizer with the highest MEAN FINAL VALIDATION accuracy (not test), its learning rate, the model configuration, and the paths of its saved model files. Save the final params of every main-experiment run to results/models/<experiment>*<optimizer>\_seed<seed>.npz. The tour rollout (a later task) will load these.
4. OUTPUTS

- results/raw/<experiment>\_<optimizer>\_lr<lr>\_seed<seed>.json: one file per run, written as soon as that run finishes.
- results/summary.csv: one row per run with columns: experiment, optimizer, lr, seed, diverged, final_test_acc, final_val_acc, final_test_bal_acc, final_val_bal_acc, final_train_loss, final_val_loss, epochs_to_90pct_final_val_acc, mean_epoch_time, median_epoch_time, mean_grad_time, mean_update_time, total_train_time. epochs_to_90pct_final_val_acc = the first (1-based) epoch whose validation accuracy is >= 0.9 x that run's final validation accuracy.
- results/summary_by_optimizer.csv: per experiment and optimizer, mean and sample standard deviation (ddof=1) of each numeric column, plus the chosen lr.
- results/run_environment.json: date, platform, CPU model and core count if available, Python and NumPy versions, git commit hash if available, and the command-line arguments.
- results/logs/train*<stage>*<timestamp>.log: everything printed to the console.

5. COMMAND LINE: python -m src.train [--stage sweep|main|same-lr|all] [--epochs 100] [--batch-size 64] [--seeds 5] [--sweep-epochs 30] [--sweep-seeds 2] [--hidden 64 64] [--data-seed 0] [--num-instances N] [--n-min A --n-max B] [--out-dir results] [--skip-existing] [--quick]

- --quick: epochs 5, seeds 1, sweep epochs 2, one sweep seed, a reduced 3-value grid, a small dataset, and output ONLY to results/quick/ (it must never touch the real results/ files).
- Progress: print one line per finished run: [k/total] optimizer, lr, seed, final val accuracy, elapsed time and estimated time remaining. Plain print only.
- --skip-existing reuses a run's JSON only if its configuration matches exactly (optimizer, lr, seed, epochs, batch size, hidden sizes, data seed); otherwise it reruns.

6. TESTS: write tests/test_train.py (pytest), using small synthetic data so the whole file runs in under about a minute:
   a. initial weights are identical across all five optimizers for the same seed and differ across seeds (compare arrays before any update).
   b. the mini-batch order is identical across optimizers for the same seed and differs across seeds (expose the batch-order generator so it can be tested).
   c. the same inputs give identical losses and accuracies on repeat runs (times excluded).
   d. every optimizer lowers the training loss on a small learnable problem.
   e. divergence is handled: an absurd learning rate (e.g. 1e6) returns diverged=True and does not raise.
   f. the timed region excludes evaluation: monkeypatch the evaluation to sleep a noticeable amount and check epoch_time does not include it.
   g. epochs_to_90pct on a hand-made curve (for example validation accuracy [0.1, 0.5, 0.8, 0.9, 0.9] gives epoch 4; show the arithmetic).
   h. learning-rate selection uses only validation data: with fake sweep results where the test accuracy would pick a different learning rate, the selection still follows validation.
   i. a saved model reloads to identical predictions.
   j. in the sweep, the test accuracy is never computed (record_test=False leaves no test values).
   k. --quick writes only under results/quick/ (use a temporary directory).
   l. balanced accuracy on hand-made examples: labels [0,0,0,1] with predictions [0,0,0,0] give accuracy 0.75 and balanced accuracy 0.5 (show the arithmetic); a class that does not occur in the labels is ignored.
7. DOCUMENTATION: write docs/training_protocol.md: the exact protocol (seeds, grid, sweep epochs, selection rule, the same_lr experiment, timing method, metric definitions, file formats) and a short "threats to validity" list with the limits you can already see. It feeds the report's methodology section.

RUN SEQUENCE (follow exactly)

1. Run python -m pytest tests/test_train.py -v and show me the real output.
2. Run python -m src.train --quick and show me the real, complete console output, then list the files it created under results/quick/.
3. Time one real-size epoch per optimizer on the real dataset (do not run the full experiment). Report the dataset size per split, the number of mini-batches per epoch, the number of runs in the full plan (sweep and main and same_lr), and your estimate of the total runtime in minutes, with the arithmetic.
4. STOP. Do not run the full experiment. Print the exact command for me to run in my own terminal, which should be: python -m src.train --stage all --epochs 100 --batch-size 64 --seeds 5. Wait for me to say it has finished.
5. When I say it has finished, read the files under results/, run these sanity checks and tell me the real outcome of each: all 5 optimizers x 5 seeds are present in both experiments; no diverged runs in the tuned experiment; the chosen learning rates are not at a grid edge; epoch-1 training losses are similar across optimizers (same initial weights); test accuracy is above the majority-class baseline of 0.7761 and say by how much (compare the margin with the standard deviation across seeds); report balanced accuracy too (the majority baseline's balanced accuracy is 1 divided by the number of classes present in the test split, about 0.143 for 7 classes); epoch times are plausible. Then give me the aggregated results tables (per experiment: optimizer, selected lr, test accuracy mean +/- std, final training loss, epochs to 90%, mean epoch time in ms) and complete headings 5 to 8 of the report below using the real numbers.

HOW YOU MUST REPORT BACK, with these 8 headings, none skipped (after step 3 report headings 1 to 4 and the quick-run results; after step 5 complete the rest):

1. What you did (step by step, plain language)
2. Files created or changed (path + one-line purpose each)
3. How it works (teach it as if I must defend this in a viva)
4. Why you made these choices (alternatives considered)
5. How to verify it (exact commands and the output I should see)
6. What I should know / be careful about (assumptions, limitations, anything that could cost marks)
7. What to write in the report about this step (2-4 bullet points)
8. Suggested next step
   In heading 6 explain: why timings must be averaged and measured on a quiet machine; why the test data was kept untouched during the learning-rate sweep; what identical initial weights do and do not guarantee; and the limits of the experiment (one architecture, one data seed, non-learning-rate hyperparameters left at defaults, a sweep that used fewer epochs than the final runs, one machine). Be honest if the ranking differs from textbook expectations, and give any explanation clearly labelled as a hypothesis, not a fact. Do not claim differences smaller than the standard deviation across seeds. Never invent results; report only what you actually ran.

## 1. What you did

1. Confirmed the current branch is feature/training.
2. Confirmed the requested earlier source modules and documentation exist and contain implementations.
3. Read the project instructions and checked the actual data, MLP, and optimizer interfaces. Their signatures match the expected interfaces; build_dataset returns X_train/y_train, X_val/y_val, X_test/y_test, a scaler, and stats.
4. Added a training harness, focused tests, and protocol documentation.
5. Ran the requested tests and quick experiment. I did not run the full experiment.

## 2. Files created or changed

- src/train.py (/C:/AI Machine Learning/coursework-training/src/train.py) — data loading, training, metrics, sweep selection, CLI, and output writing.
- tests/test_train.py (/C:/AI Machine Learning/coursework-training/tests/test_train.py) — 12 focused tests.
- docs/training_protocol.md (/C:/AI Machine Learning/coursework-training/docs/training_protocol.md) — experiment protocol and threats to validity.
- results/quick/ — quick-run outputs, listed below.

No other source modules were changed. Changes are uncommitted.

## 3. How it works

The harness builds one instance-disjoint dataset with the contract defaults: 400 instances, city counts 8–40, K=8, and data seed 0. It uses the builder’s already standardized features. Each run initializes the MLP from its training seed and uses a separate RNG with that seed for batch permutations, so optimizers with matching seeds get matching starting weights and batch order.

The sweep selects learning rates using final validation accuracy, then validation loss to break ties. The tuned and same_lr experiments record final-epoch metrics; same_lr uses 0.01 to show the cost of NOT tuning per optimizer. Epoch timing covers batch work and excludes evaluation and output writing.

## 4. Why you made these choices

I used the dataset defaults specified by the data contract rather than choosing new values. I used a separate batch-order RNG so initialization and shuffling are reproducible independently. Balanced accuracy averages recall over classes present in each split, so absent classes do not count as zero-recall classes.

The tests caught a divergence-detection gap: a non-finite parameter update on the last batch could otherwise escape detection. The harness now checks parameters after updates. Its divergence test deliberately uses a very large learning rate; NumPy emits overflow warnings for that test case.

### Quick-run results

The requested test command passed:

============================= test session starts =============================
platform win32 -- Python 3.12.0, pytest-9.2.0, pluggy-1.7.1
collected 12 items

tests/test_train.py::test_initial_parameters_same_across_optimizers_and_different_across_seeds PASSED
tests/test_train.py::test_batch_orders_share_seed_and_change_with_seed PASSED
tests/test_train.py::test_repeat_runs_have_same_metrics PASSED
tests/test_train.py::test_each_optimizer_lowers_loss_on_learnable_problem PASSED
tests/test_train.py::test_divergence_is_recorded_without_raising PASSED
tests/test_train.py::test_epoch_timing_excludes_evaluation PASSED
tests/test_train.py::test_epochs_to_ninety_percent_curve PASSED
tests/test_train.py::test_lr_selection_uses_validation_not_test PASSED
tests/test_train.py::test_saved_model_has_identical_predictions PASSED
tests/test_train.py::test_no_test_evaluation_in_sweep_mode PASSED
tests/test_train.py::test_quick_outputs_stay_in_quick_directory PASSED
tests/test_train.py::test_balanced_accuracy_ignores_absent_classes PASSED

=============================== warnings summary ===============================
tests/test_train.py::test_divergence_is_recorded_without_raising
RuntimeWarning: overflow encountered in matmul
RuntimeWarning: invalid value encountered in subtract
RuntimeWarning: overflow encountered in square
RuntimeWarning: invalid value encountered in subtract

======================= 12 passed, 4 warnings in 4.85s ========================

The quick CLI completed. Its complete console output was:

[1/15] sgd, lr=0.001, seed=100, final val accuracy=0.0400, elapsed=0.0s, ETA=0.2s
[2/15] sgd, lr=0.01, seed=100, final val accuracy=0.3600, elapsed=0.0s, ETA=0.2s
[3/15] sgd, lr=0.1, seed=100, final val accuracy=0.4400, elapsed=0.1s, ETA=0.2s
[4/15] momentum, lr=0.001, seed=100, final val accuracy=0.0800, elapsed=0.1s, ETA=0.2s
[5/15] momentum, lr=0.01, seed=100, final val accuracy=0.7600, elapsed=0.1s, ETA=0.2s
[6/15] momentum, lr=0.1, seed=100, final val accuracy=0.6400, elapsed=0.1s, ETA=0.1s
[7/15] rmsprop, lr=0.001, seed=100, final val accuracy=0.4000, elapsed=0.1s, ETA=0.1s
[8/15] rmsprop, lr=0.01, seed=100, final val accuracy=0.6800, elapsed=0.1s, ETA=0.1s
[9/15] rmsprop, lr=0.1, seed=100, final val accuracy=0.7600, elapsed=0.1s, ETA=0.1s
[10/15] adagrad, lr=0.001, seed=100, final val accuracy=0.0800, elapsed=0.1s, ETA=0.1s
[11/15] adagrad, lr=0.01, seed=100, final val accuracy=0.6800, elapsed=0.2s, ETA=0.1s
[12/15] adagrad, lr=0.1, seed=100, final val accuracy=0.6400, elapsed=0.2s, ETA=0.0s
[13/15] adam, lr=0.001, seed=100, final val accuracy=0.0800, elapsed=0.2s, ETA=0.0s
[14/15] adam, lr=0.01, seed=100, final val accuracy=0.7600, elapsed=0.2s, ETA=0.0s
[15/15] adam, lr=0.1, seed=100, final val accuracy=0.7600, elapsed=0.2s, ETA=0.0s
[1/5] sgd, lr=0.1, seed=0, final val accuracy=0.28, elapsed=0.0s, ETA=0.0s
[2/5] momentum, lr=0.01, seed=0, final val accuracy=0.76, elapsed=0.0s, ETA=0.0s
[3/5] rmsprop, lr=0.1, seed=0, final val accuracy=0.56, elapsed=0.0s, ETA=0.0s
[4/5] adagrad, lr=0.01, seed=0, final val accuracy=0.72, elapsed=0.0s, ETA=0.0s
[5/5] adam, lr=0.01, seed=0, final val accuracy=0.68, elapsed=0.0s, ETA=0.0s
[1/5] sgd, lr=0.01, seed=0, final val accuracy=0.64, elapsed=0.0s, ETA=0.0s
[2/5] momentum, lr=0.01, seed=0, final val accuracy=0.76, elapsed=0.0s, ETA=0.0s
[3/5] rmsprop, lr=0.01, seed=0, final val accuracy=0.56, elapsed=0.0s, ETA=0.0s
[4/5] adagrad, lr=0.01, seed=0, final val accuracy=0.72, elapsed=0.0s, ETA=0.0s
[5/5] adam, lr=0.01, seed=0, final val accuracy=0.68, elapsed=0.0s, ETA=0.0s
Wrote run outputs under results\quick

Files created under results/quick/:

best*config.json
best_lr.json
dataset_info.json
lr_sweep.csv
run_environment.json
scaler.json
summary.csv
summary_by_optimizer.csv
logs/train_all_20261213_024733.log
models/same_lr*{adagrad,adam,momentum,rmsprop,sgd}_seed0.npz
models/tuned_{adagrad,adam,momentum,rmsprop,sgd}_seed0.npz
raw/same_lr_{adagrad,adam,momentum,rmsprop,sgd}_lr0.01_seed0.json
raw/tuned_{adagrad,adam,momentum,rmsprop,sgd}\_lr\*\_seed0.json

This quick dataset had 130 training, 25 validation, and 26 test examples; it needed 3 training batches per epoch at batch size 64. Its measured majority-class test baseline was 0.7308. These are quick-mode figures, not real-size experiment results.

Because this session is in a sandbox, I did not time real-size epochs. A runtime estimate from quick-mode timings would not be valid for your machine. The baseline full plan is 90 sweep runs plus 25 tuned and 25 same_lr runs: 140 runs, or 7,700 run-epochs. If both grid edges need both allowed extensions, the plan can reach 180 runs and 8,900 run-epochs. I did not run the full experiment.

## 5. How to verify it

The commands run here were:

python -m pytest tests/test_train.py -v
python -m src.train --quick

The tests passed, and quick mode wrote to results/quick/. The full experiment command for your own terminal is:

python -m src.train --stage all --epochs 100 --batch-size 64 --seeds 5

## 6. What you should know / be careful about

Timing varies with machine load and hardware; average it across runs and measure on a quiet machine. The sweep does not evaluate test metrics, which keeps the test split out of learning-rate selection. Identical initialization controls one source of variation, but it does not make optimizer trajectories identical: updates and optimizer state differ.

The planned results still have limits: one architecture, one data seed, other optimizer hyperparameters fixed at defaults, a shorter sweep than final training, and one machine. The quick run is too small and short to support optimizer-ranking claims.

## 7. What to write in the report about this step

- The harness fixes the generated dataset, model initialization, and mini-batch order across optimizers for each matching seed.
- Learning rates are selected by validation accuracy and validation loss; test metrics are recorded only in the subsequent experiments.
- Timing separates gradient calculation and parameter updates, while epoch timing excludes evaluation and file output.
- The current test and quick-run results validate the harness path, not the full experiment’s performance conclusions.

## 8. Suggested next step

Run the exact full-experiment command above in your own terminal. After you report that it has finished, I’ll inspect the generated results and complete the requested checks and report sections.
