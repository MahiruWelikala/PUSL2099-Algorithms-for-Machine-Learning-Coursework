# Rollout and training plots

## Definitions and interpretation

The rollout chooses one of the nearest unvisited candidates at each step from the shared `extract_step_features` routine, standardizes with the saved training scaler, masks padded logits, and selects the highest remaining logit (NumPy argmax resolves ties toward the lower slot). The returned tour contains every city once and does not repeat its start. Scoring adds the closing edge from the final city to the starting city.

For tour length `L` and reference length `R`, the relative gap is `(L-R)/R`. The paired relative difference to nearest neighbour is `(L_MLP-L_NN)/L_NN`, paired on the same instance. Candidate-0 agreement is the fraction of decisions selecting the nearest candidate; it is a step-level agreement measure. Bootstrap intervals resample instance-level paired differences 10,000 times with a fixed seed.

The training-loss reference predicts each class using its frequency in the training labels, and its cross-entropy is evaluated on the split shown. It is a reference distribution, not a trained model. Curves show mean across seeds with one standard deviation. Training loss is the running batch loss during updates. Convergence diagnostics are calculated after training: (a) first 1-based epoch at which training loss is at most `1.1 * that run's final training loss`; (b) the 1-based epoch of minimum validation loss and its minimum and final values. They were not used for learning-rate selection.

For n=10 the reference uses exact Held-Karp and the gap is an optimality gap. For n=20 and n=100, the reference is nearest-neighbour followed by 2-opt, so report a gap to the 2-opt reference; it is not an optimality guarantee and negative gaps are possible. The rollout evaluation uses n=100 outside the training range n=8–40, as a larger-instance generalization check. The given 100-city dataset is a single test-only case study. Teacher-forced classification accuracy follows true reference prefixes; closed-loop rollout feeds its own previous choices into later decisions, so early errors change later states and can compound.

## Algorithm

```text
normalize coordinates once; visited = {start}; tour = [start]
while an unvisited city remains:
    make features from current city, start, and all unvisited cities
    apply the saved scaler; run one MLP forward pass
    set padded candidate logits to negative infinity
    if any valid logit is non-finite: choose nearest candidate and count fallback
    otherwise choose argmax (ties use first/lowest candidate slot)
    append selected city; mark visited
return tour (closing edge is added when scoring)
```

At each of n−1 steps the current implementation ranks up to n remaining cities, giving O(n²) candidate search overall. Feature rows are shared with the training builder. The dense MLP forward pass is constant work per step for the fixed architecture.

## Regeneration commands

From the repository root:

```powershell
python -m src.plots --only training
python -m src.rollout --quick
python -m src.rollout
python scripts/demo_n100.py
python scripts/runtime_benchmark.py --quick
python scripts/runtime_benchmark.py
python -m src.plots --only rollout
python -m src.plots --only runtime
```

The full runtime command is intended to be run on the machine whose performance is being reported. `--quick` writes only under `results/runtime_quick/`; rollout quick output is isolated under `results/rollout_quick/`.

## Artifact index

Figures: `loss_vs_epochs.png` and `loss_vs_epochs_logy.png` show running training loss and its log view; `val_loss_vs_epochs.png` shows validation loss; `accuracy_vs_epochs.png` and `balanced_accuracy_vs_epochs.png` show validation/test curves; `time_per_epoch.png` breaks out gradients and updates; `final_accuracy_bar.png` compares final tuned and same-rate accuracy; `lr_sweep.png` shows sweep scores and selected rates; `same_lr_*.png` show fixed-rate curves; `tour_n100_mlp_vs_reference.png` compares one synthetic tour pair; `tour_given_instance.png` compares given-instance tours on MDS coordinates; `rollout_gap_by_optimizer.png` compares reference gaps; `runtime_scaling.png` plots measured and fitted runtime.

Tables: `main_results` reports final classification metrics; `convergence` reports the post-hoc definitions above; `timing` reports training timings and optimizer state buffers; `lr_sweep_summary` reports selected and top sweep rates; `rollout_summary` and `runtime` report rollout and runtime evidence when available. Markdown and LaTeX copies are emitted for training tables.

## Limitations and results

The dataset has one data-generation seed; examples from the same instance are correlated. The given instance is only one case study. The MDS view is reconstructed from distances while tour scoring for this instance must use the original distance matrix. The 2-opt reference is not proven optimal for n>12. Teacher-forced accuracy does not directly establish closed-loop tour quality. Runtime depends on hardware, operating-system load, Python/NumPy builds, and memory pressure; do not compare sandbox timings as if they were local-machine evidence. The benchmark does not measure n=100,000 unless it reaches that size; any fitted value there is explicitly an extrapolation. The requested 100,000-city line appears inconsistent with typical coursework sizes and is treated as a benchmark upper bound/template remnant, not a claimed measured result.

Results are to be completed from the actual generated files after the rollout and local runtime evidence are available; no values are asserted here.
