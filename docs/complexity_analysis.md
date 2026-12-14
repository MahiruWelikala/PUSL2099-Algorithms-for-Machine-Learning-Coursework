# Algorithmic and Time Complexity Analysis

## Part I — analytical model

### Notation and worked parameter count

Let a mini-batch contain (B) examples, let the network widths be (n_0,n_1,\ldots,n_L), let (L) be the number of affine (weight) layers, and let the output width be (n_L=K). Let

\[
S=\sum_{l=1}^{L}n_{l-1}n_l,\qquad
P=\sum_{l=1}^{L}(n_{l-1}n_l+n_l).
\]

Here (S) counts weight entries (and multiply-accumulates per example in a dense forward pass); (P) includes both weights and biases. In dataset-scale notation, (N) is the number of training rows and (E) the number of epochs. For a uniform hidden width (h) and (d) hidden layers, the widths are ([n_0,h,\ldots,h,K]), with (L=d+1).

For `[34, 64, 64, 8]`, the three weight matrices contain

\[
34\cdot64+64\cdot64+64\cdot8=2176+4096+512=6784
\]

entries. There are (64+64+8=136) biases, so (P=6784+136=6920). This agrees with `MLP.init_params`, which creates `W1 (34,64)`, `W2 (64,64)`, `W3 (64,8)` and corresponding bias vectors.

### Forward pass

At layer (l), the code computes (Z_l=A_{l-1}W_l+b_l). The matrix multiply uses (B n_{l-1}n_l) multiply-accumulates (MACs). Counting one multiply and one add as two floating-point operations gives (2BS) FLOPs for all affine products. Bias addition, hidden activations, stable softmax, and loss reduction add (O(B\sum_l n_l)) elementwise work. Thus

\[
T_{forward}=O(BS+B\sum_l n_l)=O(BS).
\]

The returned cache has keys `A0`, and `Z_l` and `A_l` for every layer. `A0` is the validated input array. For hidden layers, `Z_l` and `A_l` are distinct arrays; for the linear output, `A_L` and `Z_L` reference the same logits array. Counting unique array storage, the cache is

\[
8B\left(n_0+2\sum_{l=1}^{L-1}n_l+n_L\right)\text{ bytes}
\]

when the input is included as the `A0` cache entry. The forward computation itself creates the hidden pre-activations/activations and output logits, so its newly allocated cache payload excludes the aliased input term. In either convention the asymptotic cache space is (O(B\sum_l n_l)). The output logits are returned separately but alias `Z_L`/`A_L`.

### Backward pass and total gradient calculation

For every layer, `backward` computes

\[
dW_l=A_{l-1}^{\mathsf T}dZ_l,
\]

which costs (B n_{l-1}n_l) MACs. To propagate through a hidden layer, it also computes

\[
dA_{l-1}=dZ_lW_l^{\mathsf T},
\]

with the same layer-sized MAC count. This second product is performed only for (l>1): the input derivative is not needed. Therefore the exact backward matrix-product count is

\[
BS+B\sum_{l=2}^{L}n_{l-1}n_l
=B(2S-n_0n_1)\text{ MACs}.
\]

Forward plus backward is therefore

\[
BS+B(2S-n_0n_1)=B(3S-n_0n_1)\text{ MACs},
\]

before lower-order elementwise work. The often-used “about three forward passes” shorthand is an upper approximation: the exact matrix-MAC ratio is (3-n_0n_1/S). For `[34,64,64,8]`, that is (3-2176/6784\approx2.679). The backward pass itself is (2-n_0n_1/S\approx1.679) forward matrix workloads for this architecture, approaching 2 for networks whose first layer is a small part of (S). Counting FLOPs doubles each MAC count. `loss_and_grads` also computes stable cross-entropy and its softmax gradient, both lower order for these dense layers. The gradient dictionary contains one array per parameter, so gradient storage is (O(P)).

### Optimizer arithmetic, time, and state

The update counts below treat one elementwise addition, subtraction, multiplication, division, or square root as one operation per parameter. Scalar hyperparameter expressions and the scalar Adam bias-correction powers are excluded from the per-parameter count. The counts follow each subclass’s `_update` statements and agree with `docs/optimizers_math.md`.

| Optimizer | Per-parameter arithmetic from the implementation | Count | Persistent buffers |
|---|---|---:|---:|
| SGD | `lr*g` (multiply), then `theta -= ...` (subtract) | 2 | 0 |
| SGD + Momentum | `beta*v` (multiply), `+g` (add); `lr*v` (multiply), parameter subtract | 4 | 1 |
| RMSprop | state: `rho*s` (multiply), `(1-rho)*g*g` (2 multiplies), add (4); parameter: `sqrt`, `+eps`, `lr*g`, divide, subtract (5) | 9 | 1 |
| AdaGrad | state: `g*g` (multiply), add (2); parameter: `sqrt`, `+eps`, `lr*g`, divide, subtract (5) | 7 | 1 |
| Adam | first moment: 2 multiplies + add (3); second: 3 multiplies + add (4); two bias-correction divisions (2); square root + epsilon (2); `lr*m_hat`, divide, subtract (3) | 14 | 2 plus scalar step counter |

All five updates are (O(P)) per call because each parameter is touched a constant number of times. `NUM_STATE_BUFFERS` in the implementation is 0, 1, 1, 1, and 2. The constructors allocate these buffers immediately, rather than lazily. Persistent state bytes are therefore (8kP) for float64 buffers and (k\in\{0,1,1,1,2\}), plus ordinary Python dictionaries, array headers, and Adam’s scalar counter. Expressions such as `g*g`, `np.sqrt(state)`, and chained products can allocate temporary NumPy arrays; peak memory during an update can exceed the persistent state. Each `step` also validates dictionaries by looping over the parameter-array keys, adding (O(A)) Python work for (A) arrays.

The `docs/optimizers_math.md` arithmetic table gives the same operation totals (2, 4, 9, 7, 14). No discrepancy was found in those counts. They are source-level counts, not a claim that all operations have equal latency.

### Mini-batch, epoch, and training cost

For a batch, dense loss and gradient computation costs (O(BS)); the optimizer adds (O(P)). For (N) rows, an epoch uses approximately (N/B) mini-batches, including a possible final partial batch:

\[
T_{epoch}=O\left(\frac NB(BS+P)\right)
=O(NS+\frac NB P).
\]

Over (E) epochs,

\[
T_{train}=O\left(E(NS+\frac NB P)\right).
\]

If (c_{opt}) is the optimizer’s counted elementwise operations per parameter, its arithmetic share relative to the approximate (6BS) forward-plus-backward FLOPs is

\[
\frac{c_{opt}P}{6BS}.
\]

When (P\approx S), this is approximately (c_{opt}/(6B)). It predicts a smaller optimizer share as batch size grows. This is a prediction to compare with timings: NumPy and Python overhead can be important when the model is small.

### Training memory

Ignoring allocator and Python-object overhead, one training step holds parameters (P), gradients (P), (kP) optimizer-state scalars, and the forward cache. With float64 arrays, the leading storage is

\[
8(2+k)P+8B\left(n_0+2\sum_{l=1}^{L-1}n_l+n_L\right)\text{ bytes},
\]

with (k=0,1,1,1,2) for the five optimizers. Batch inputs/labels and temporary arrays add to peak usage. The bias gradients and optimizer buffers are included in (P); Adam’s scalar counter is negligible asymptotically.

### Tour features and example construction

`extract_step_features(norm_coords, current_city, start_city, unvisited_cities, K=8)` calculates deltas and Euclidean distances for each unvisited city, sorts the unvisited IDs, and then calls `np.argsort` on all distances before retaining the first (K). Thus it uses (O(n)) distance work plus two full sorts, (O(n\log n)) per decision for (m\leq n) unvisited cities. The fixed-size feature assembly is (O(K)). Since (K=8) and the feature width (4K+2=34) are fixed, one MLP forward pass per decision is constant in (n), (O(S)) for the fixed architecture. Repeating feature construction for a complete tour costs \(\sum_{m=1}^{n-1}O(m\log m)=O(n^2\log n)\) in this implementation. An idealized linear top-(K) selection would instead lead to (O(n^2)) total search work; that is not the current code path.

A spatial index such as a k-d tree or grid could reduce expected nearest-neighbour queries toward (O(\log n)) or local expected work, but efficiently removing or ignoring visited cities complicates the structure and its worst-case guarantees. This is a design discussion, not a measured result. `src/rollout.py` is outside this task: the tour argument here describes repeated use of the implemented feature pipeline and a fixed-width single-sample MLP, to be checked against a later runtime study.

`build_examples(coords, tour, K=8, normalize=True)` normalizes once and then iterates over (n-1) tour steps. Each step builds the unvisited array, computes the same sorted candidate features, and checks whether the next city is in the at-most-(K) candidate list. With fixed (K), total work is (O(n^2\log n)) for this implementation; collecting the output rows requires (O(nK)=O(n)) space when (K) is fixed. This excludes finding the reference tour itself.

### Reference solvers and training labels

`solve_held_karp` stores a dynamic-programming cost and parent for each visited-subset/end-city state and tests predecessor cities. Its time is (O(n^2 2^n)) and its space is (O(n2^n)). The concrete code allocates a float64 cost table and an int32 parent table. `solve_nearest_neighbour` scans the current distance row with visited entries masked on each of (n-1) steps, for (O(n^2)) time; converting coordinates to a distance matrix also costs (O(n^2)) time and space.

`two_opt` considers (O(n^2)) edge pairs in a full pass. The function’s docstring describes this as (O(n^2)) per pass and (O(Qn^2)) for (Q) passes. However, the implementation reverses Python list slices on each improvement; each reversal can itself cost (O(n)), so the docstring’s comparison count does not by itself establish an (O(n^2)) bound for the full pass including reversals. The number of passes until no improvement has no useful general small bound; the function documentation describes adversarial worst cases as exponential. We will measure the actual solver without claiming an unprovided pass count: `two_opt` returns only a tour, not its pass count. The slice-reversal issue is a source documentation/complexity discrepancy in `src/solvers.py`, `two_opt`; a suggested fix is to document pair-check and reversal costs separately or change the reversal implementation and then re-derive the bound. No source change is made here.

`solve_nn_two_opt` composes nearest neighbour with `two_opt`; `solve_reference_tour` selects Held-Karp up to its threshold and nearest-neighbour plus 2-opt above it. If label generation includes solving a tour, add that solver’s cost to the (O(n^2\log n)) feature-building cost. The supplied `build_dataset` generates instances, obtains reference tours, and then calls `build_examples`; its total includes both terms.

### Summary and model limitations

| Operation | Time | Extra space (leading terms) |
|---|---|---|
| Dense forward pass | (O(BS)) | cache (O(B\sum n_l)) |
| Backpropagation | (O(BS)); exactly (B(2S-n_0n_1)) matrix MACs | gradients (O(P)), plus cache |
| One optimizer update | (O(P)) | (kP) persistent scalars; temporary arrays possible |
| One epoch | (O(NS+(N/B)P)) | parameters + gradients + state + cache |
| Held-Karp | (O(n^22^n)) | (O(n2^n)) |
| Nearest neighbour | (O(n^2)) | (O(n^2)) when coordinates are converted to distances |
| One 2-opt pass | (O(n^2)) pair checks, plus list-slice reversal work | (O(n^2)) distance matrix plus tour |
| `build_examples` for a supplied tour | (O(n^2\log n)) with full sorts at each step | (O(nK)) output plus per-step arrays |
| Stepwise complete tour feature search | (O(n^2\log n)) as implemented | (O(n)) scratch beyond fixed MLP/cache |

These are idealized operation bounds. Real timings also depend on cache capacity and memory bandwidth, BLAS/LAPACK implementation and threading, allocation of NumPy temporaries, and Python/NumPy call overhead at small sizes. Matrix work can be compute-bound while elementwise updates and sorting can be memory-bound. The experiments in Part II measure one machine and cannot establish a universal ranking.

## Part II — empirical measurements

This section reports the completed full run in `results/complexity/`: 30 repetitions per timing series, one discarded warm-up, and the single-thread BLAS environment recorded in `environment.json`. That record identifies Windows 11, Python 3.12.0, NumPy 2.4.0, Intel Family 6 Model 154, 8 logical cores, and about 25.4 GB RAM. These measurements describe one environment. Detailed values are in the generated CSVs and Markdown tables; the [fit summary](../results/complexity/tables/fit_summary.md) is the source for fit coefficients. “Compute-dominated” means median time greater than ten times the smallest time in that series; some subsets contain only two points, which makes their slopes weak evidence.

### Model timing

| Experiment | Predicted behavior | Measured result and assessment |
|---|---|---|
| Batch, forward | Linear in B when fixed overhead is small. | Whole-range slope 0.69 (R² 0.869); compute subset (4 points) 1.40 (R² 0.972). Linear time-vs-MAC fit R² 0.994, implied 12.46 GFLOP/s. The large-batch trend agrees with linear growth; the all-range slope is overhead-affected. |
| Batch, loss_and_grads | Linear in B; backward time is derived by subtracting forward time. | Whole slope 0.46 (R² 0.742); subset (4 points) 0.91 (R² 0.994). Linear MAC fit R² 0.998, implied 7.98 GFLOP/s. The subset and linear fit agree with the prediction. |
| Width, forward | Leading matrix work grows as h². | Whole slope 1.41 (R² 0.983); subset (4 points) 1.75 (R² 0.990); linear MAC fit R² 0.9997, implied 15.65 GFLOP/s. The MAC fit supports quadratic leading work, while the measured exponent remains below 2. |
| Width, loss_and_grads | Leading matrix work grows as h². | Whole slope 1.54 (R² 0.873); subset (3 points) 3.21 (R² 0.955); linear MAC fit R² 0.957, implied 2.12 GFLOP/s. The subset does not agree with 2. At h=1024 the median was 0.197 s, q25 0.0302 s, q75 0.232 s. Hypothesis: memory pressure, allocator behavior, or contention affected this variable measurement; repeat independently while monitoring memory to test it. |
| Depth, forward | Linear in hidden-layer count d for fixed width. | Whole slope 1.26 (R² 0.915); subset has 2 points and slope 1.79; linear MAC fit R² 0.941, implied 6.26 GFLOP/s. Direction agrees, but the two-point subset is inconclusive and there are non-monotonic timings at d=4 and 8. |
| Depth, loss_and_grads | Linear in d for fixed width. | Whole slope 1.05 (R² 0.871); subset has 2 points and slope 1.30; linear MAC fit R² 0.988, implied 7.28 GFLOP/s. Whole-range result agrees approximately; subset is inconclusive. |

See [batch fits](../results/complexity/tables/model_batch_fits.md), [width fits](../results/complexity/tables/model_width_fits.md), and [depth fits](../results/complexity/tables/model_depth_fits.md). Implied GFLOP/s assumes two FLOPs per MAC and is not peak hardware throughput.

### Optimizer timing and memory

| Optimizer | All-point slope | Subset slope | P=10⁷ median / ns per parameter / ratio to SGD |
|---|---:|---:|---:|
| SGD | 1.11 | 1.02 (4 points) | 0.0299 s / 2.99 / 1.00 |
| SGD + Momentum | 1.08 | 1.01 (5 points) | 0.0749 s / 7.49 / 2.51 |
| RMSprop | 0.65 | 0.41 (5 points) | 0.170 s / 17.0 / 5.69 |
| AdaGrad | 1.26 | 0.84 (5 points) | 0.130 s / 13.0 / 4.36 |
| Adam | 1.24 | 1.03 (5 points) | 0.289 s / 28.9 / 9.66 |

O(P) predicts slope near 1. SGD, momentum, and Adam support this in the selected subsets; RMSprop and AdaGrad do not show a stable slope near 1. Timings fluctuate strongly at smaller P. Hypothesis: cache transitions, temporary allocations, or contention contribute; fresh-process repeats and hardware counters would test these explanations. The generated fit summary includes NaN linear-time-vs-MAC rows for optimizer experiments because these vary P, not MACs; those rows do not apply.

The predicted optimizer share c_opt P/(6BS) was lower than measured for every tested pair. At B=16, observed shares ranged 0.095–0.592 versus predicted 0.021–0.149; at B=64, 0.048–0.445 versus 0.0053–0.037; at B=256, 0.027–0.133 versus 0.0013–0.0093. Both prediction and measurement decrease with B. Hypothesis: Python dict loops and separate NumPy operations are significant for this 6,920-parameter model; repeat with larger MLPs at fixed B to test.

At P=10⁶, persistent buffers are exactly 0, 8, 8, 8, and 16 MB decimal for SGD, momentum, RMSprop, AdaGrad, and Adam. Peak extra allocations were 0.998, 1.996, 2.994, 2.994, and 4.990 multiples of 8P, respectively. Forward-cache unique bytes exactly matched the analytic formula at every B=1 through 4096; at B=4096 both measured and expected were 9,764,864 bytes. See [optimizer updates](../results/complexity/tables/optimizer_updates.md), [optimizer memory](../results/complexity/tables/memory_optimizer.md), and [forward cache](../results/complexity/tables/memory_forward_cache.md).

### Feature construction and solvers

| Experiment | Prediction | Measured result and assessment |
|---|---|---|
| Single-sample forward vs n | Constant in n for fixed input width. | 12–13 microseconds at every n in {10,20,50,100,200,400}; consistent by construction. This excludes feature search. |
| build_examples | O(n² log n) from sorting all unvisited candidates each step. | Whole slope 1.22 (R² 0.995); subset n=100,200,400 slope 1.44 (R² 0.999). Five-instance median rose from 0.000831 s at n=10 to 0.0808 s at n=400. The measured finite-range exponent is below 2 and does not confirm the asymptotic bound. Hypothesis: finite-size and per-step overhead obscure the trend; larger n or isolated sort profiling would test it. |
| Nearest neighbour | O(n²) repeated scan. | 48 microseconds at n=20 to 4.45 ms at n=400; fitted slope about 1.49. This finite-range slope is below 2. Hypothesis: fixed overhead matters at smaller n; larger sizes would test the asymptotic trend. |
| Nearest neighbour + 2-opt | O(n²) pair checks per pass; total also depends on pass count and slice reversals. | 0.235 ms at n=20 to 0.183 s at n=400; fitted slope 2.23. Near quadratic over this range, but pass count is unavailable, so no total worst-case bound is established. |
| Held–Karp | Consecutive growth factor approximately (n/(n−1))²·2. | Ratios n=6→7 through 12→13: 2.38, 2.35, 2.33, 2.27, 2.25, 2.37, 2.15. Predicted: 2.72, 2.61, 2.53, 2.47, 2.42, 2.38, 2.35. Broad agreement with O(n²2ⁿ); n=13 has a wide IQR (0.0640–0.586 s). Its plotted log-log slope 7.55 is not a valid test of exponential growth. |

Tables: [single forward](../results/complexity/tables/single_sample_forward.md), [example construction](../results/complexity/tables/tour_build_examples.md), [nearest neighbour and 2-opt](../results/complexity/tables/tour_reference_solvers.md), and [Held–Karp](../results/complexity/tables/tour_held_karp.md). The example-construction timing excludes tour-solving time.

### Figures and generated evidence index

The model plots show overall growth with B, width, and depth, but contain crossings and irregular timings, especially at small sizes; the fits are diagnostics rather than proofs. Optimizer times increase overall with P, though there are noisy intermediate points. Measured optimizer shares sit above their arithmetic predictions and fall as B increases. Memory matches persistent-buffer counts and shows additional transient allocation. Single-sample MLP time is flat over n. Feature construction grows monotonically but its measured slope is below the asymptotic bound. Nearest neighbour is below the quadratic reference over the tested range; 2-opt is close to quadratic. Held–Karp grows steeply; use size-to-size ratios rather than its plotted power-law slope.

| Figure | What it shows |
|---|---|
| [batch size scaling](../results/complexity/figures/batch_size_scaling.png) | Forward and gradient time vs B; fit and slope-1 references. |
| [width scaling](../results/complexity/figures/width_scaling.png) | Forward and gradient time vs h; fit and slope-2 references. |
| [depth scaling](../results/complexity/figures/depth_scaling.png) | Forward and gradient time vs d; fit and slope-1 references. |
| [optimizer update scaling](../results/complexity/figures/optimizer_update_scaling.png) | Five update times vs P, fits, slope-1 reference. |
| [optimizer share](../results/complexity/figures/optimizer_share.png) | Measured update share and arithmetic prediction vs B. |
| [optimizer memory](../results/complexity/figures/optimizer_memory.png) | Persistent buffers and peak extra bytes as multiples of 8P. |
| [single-sample forward](../results/complexity/figures/single_sample_forward.png) | Fixed-width forward time vs n. |
| [feature/example construction](../results/complexity/figures/tour_build_examples.png) | build_examples times, fit, and quadratic reference. |
| [heuristic solver timing](../results/complexity/figures/tour_solvers.png) | Nearest-neighbour and NN+2-opt times, fits, quadratic references. |
| [Held–Karp timing](../results/complexity/figures/held_karp.png) | Solver timing, visual log-log fit, and normalized n²2ⁿ reference. |

Generated Markdown tables are under results/complexity/tables/: model_batch, model_width, model_depth and their fit tables; optimizer_updates and per-optimizer fit tables; optimizer_share; memory_optimizer; memory_forward_cache; single_sample_forward; tour_build_examples and its fit table; tour_reference_solvers; tour_held_karp; fit_summary.

### Limits of these measurements

- One Windows machine and Python/NumPy/OpenBLAS build; single-thread BLAS improves repeatability but does not predict multithread deployment.
- Medians of 30 repetitions; some quartile ranges are wide, notably large-width gradients and Held–Karp at n=13.
- Small sizes are affected by Python, NumPy-call, timer, and allocator overhead. The compute-subset rule does not prove an asymptotic regime.
- No GPU was measured.
- Tour feature analysis times build_examples and existing solvers; it is not closed-loop rollout timing. rollout.py was deliberately outside this task.
- The finite feature-construction range does not resolve its O(n² log n) asymptotic bound.
- The 2-opt experiment lacks pass counts and cannot establish worst-case total complexity.
- A log-log slope is not suitable for Held–Karp's exponential law; use growth ratios instead.
