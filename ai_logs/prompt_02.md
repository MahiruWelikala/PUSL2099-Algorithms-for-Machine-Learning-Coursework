[PUSL2099-Algorithms-for-Machine-Learning-Coursework](file;file:///c%3A/Users/Jazzstation/Documents/PUSL2099-Algorithms-for-Machine-Learning-Coursework) 
You are my pair-programming mentor and engineer for a university group coursework: PUSL2099 Algorithms for Machine Learning (C1). This is a fresh session with no memory of earlier work. Work inside the current folder.

STEP 0: ORIENT FIRST (before changing anything)
Run git branch --show-current. You must be on branch "feature/data-pipeline". If not, stop and tell me.
Read README.md, AI_LOG.md, requirements.txt, results/environment.txt and the files in src/ and tests/. Summarize in a few lines what already exists.
Other members are working in parallel on other branches (src/mlp.py, src/optimizers.py). Do NOT edit those files.
Files you own in this task: src/data.py, src/solvers.py, tests/test_data.py, docs/data_contract.md, figures in results/figures/, and ONE appended row in AI_LOG.md. Touch nothing else.

Project context (summary)
Intelligent Routing & Decision System: an MLP decision block chooses which city to visit next so that a tour visits all cities and returns to the start (TSP-style). Python 3.10+, NumPy for core logic, matplotlib/pandas/scipy allowed. The assignment says higher accuracy does not give higher marks; documented logic does. The core code must be understandable and explainable line by line by the group members, so write clear, well-commented code.

Design decisions (follow these):
Labels come from a reference solver (exact DP for small n, nearest-neighbour + 2-opt for larger n). Each step of the reference tour becomes one training example.
Features per step, using the K=8 nearest unvisited cities sorted by distance: for each candidate the relative (dx, dy) and the distance; plus the distance from the current city back to the start city; plus the fraction of cities visited; plus a K-length validity mask as INPUT features (1 for a real candidate, 0 for padding). The label is the index (0..K-1) of the candidate that the reference tour visits next.
Padding rule: when fewer than K unvisited cities remain, pad the missing candidates with a clearly documented value (e.g. 0) and set their mask entries to 0. The mask is part of the input so the MLP itself needs NO masking logic; invalid candidates are masked only at rollout time later. Explain this choice.
Report the exact input feature dimension (I expect 4K+2 = 34 for K=8; confirm).

KNOWN FACTS ABOUT THE GIVEN DATASET (verify them yourself, do not just trust them)
data/tsp_data_100_distance_matrix.csv is a 100x100 symmetric distance matrix. The first column is a label column with no header name (pandas shows "Unnamed: 0"), the other headers are City_0..City_99, the diagonal is 0, values range from about 0.6 to 127 with 2 decimals, and it appears to be a 2D Euclidean layout rounded to 2 decimals.

TASKS

load_given_dataset(path):
Read the CSV with the first column as the index. Verify and report: shape, NaNs, symmetry, zero diagonal, min/max off-diagonal values, that row labels equal column labels, and the number of triangle-inequality violations (expected to be tiny and due to rounding).
Reconstruct 2D coordinates with classical MDS (double centering of the squared distance matrix, top 2 eigenvectors). Report the fraction of variance explained by the top 2 eigenvalues and the max/mean error between the original matrix and the distances of the reconstructed coordinates. Explain that the coordinates are defined only up to rotation, reflection and translation, and why that is fine.
Return BOTH the original distance matrix (used to score tour lengths) and the reconstructed coordinates (used for features and plots), plus the city labels.
Never modify the original CSV. Any cleaning must happen in code so it can be documented.
If anything contradicts the facts above, STOP and ask me before continuing.

generate_instance(n, seed): random city coordinates in the unit square.

Per-instance normalization: rescale each instance's coordinates by its bounding-box size (or another documented rule) before building features, so synthetic unit-square instances and the given instance (scale roughly 0 to 100) produce features on the same scale. Reported tour lengths must be in original units (for the given instance, from the original distance matrix). Explain this choice and its limits.

Reference solvers in src/solvers.py: exact Held-Karp DP for n <= 12; nearest-neighbour + 2-opt for larger n; tour_length(dist_or_coords, tour) that works with a distance matrix and with coordinates. Document the time complexity of each solver in its docstring.

build_examples(coords, tour, K=8): per-step training examples as described above. If the true next city is not among the K nearest unvisited cities, skip that example and count how many were skipped.

build_dataset(num_instances, n_range, seed): returns X, y, plus a train/validation/test split by INSTANCE (not by step, to avoid leakage). Standardize features using training-set statistics only, and save the scaler parameters (e.g. to results/ or data/ as .npz or .json). Do not standardize the 0/1 mask columns in a way that breaks them; explain what you did.

Print dataset statistics: number of examples, class distribution, skipped count, feature shape.

The given instance must be usable through the same feature pipeline (build_examples and, later, the rollout) as a TEST-ONLY instance. It must never be used for training or for choosing hyperparameters. Confirm this in your report.

Write docs/data_contract.md for the other members, stating exactly: the function names and signatures in src/data.py and src/solvers.py; the shape and dtype of X and y for each split; the feature column order; the value of K; the padding and mask rules; where the scaler file is saved and how to apply it; how to load the given instance; and one short code example of calling build_dataset.

Write tests/test_data.py covering: tour validity (each city exactly once), Held-Karp optimality vs brute force for n=7, feature shape, no leakage between splits (instance ids are disjoint), the CSV loader (shape 100x100, symmetric, zero diagonal), MDS reconstruction error being small, and that normalization makes a copy of an instance with coordinates multiplied by 100 produce identical features.

Run the tests and show me the real output. Create one plot of a reference tour for n=20 and one plot of the given 100 cities (reconstructed coordinates) with the 2-opt reference tour in results/figures/, and describe both. Report the reference tour length for the given instance computed from the ORIGINAL matrix.

GIT RULES
Stay on branch "feature/data-pipeline". Do not merge, rebase onto, or edit main.
When finished, run the tests, then commit only your files with a clear message (e.g. "Prompt 02: data pipeline, solvers, CSV loader (AI-generated with Codex)"). Do NOT push; tell me the exact push command instead.
Append one row for this task to AI_LOG.md (Date | Prompt number | Prompt summary | Full output location: ai_logs/prompt_02.md | What was used in the code). I will save the full prompt and your full reply to ai_logs/prompt_02.md myself.

HOW YOU MUST REPORT BACK
After finishing, give a detailed report with these headings, none skipped:

What you did (step by step, plain language)

Files created or changed (path + one-line purpose each)

How it works (explain the key concepts and logic as if teaching a student who must defend this in a viva)

Why you made these choices (alternatives considered)

How to verify it (exact commands and the output I should see)

What I should know / be careful about (assumptions, limitations, anything that could cost marks)

What to write in the report about this step (2-4 bullet points)

Suggested next step
Be honest about anything that failed or that you are unsure about. Never invent results; only report what you actually ran.

In heading 6, explicitly explain: why splitting by instance matters, why class imbalance could matter here, what the accuracy ceiling means given that optimal tours are not always the nearest neighbour, why a 2-opt tour for n=100 is a near-optimal reference and not a proven optimum, and what it means that the given dataset is a single instance used only for testing.


Continue

Waiting for the CSV verification and MDS check script to finish.

1. What you did (step by step, plain language)

  
Verified branch and oriented in the repo: Confirmed git branch --show-current is feature/data-pipeline, read the existing stubs and config files, and left all other modules (src/mlp.py, src/optimizers.py, etc.) untouched.

  
Verified the given 100-city CSV without modifying it: Loaded data/tsp_data_100_distance_matrix.csv with index_col=0 and verified all structural and metric facts, then reconstructed 2D coordinates via Classical Metric MDS (validate_distance_matrix, reconstruct_coordinates_mds, load_given_dataset).

  
Implemented reference TSP solvers in src/solvers.py: Built validate_tour, pairwise_distance_matrix, as_distance_matrix, tour_length (supporting both (n, 2) coordinates and (n, n) distance matrices, including (2, 2) disambiguation), solve_brute_force (for testing), solve_held_karp (exact bitmask DP for n <= 12), solve_nearest_neighbour, two_opt, solve_nn_two_opt, and solve_reference_tour.

  
Implemented coordinate normalization, step-level features, and instance-split dataset pipeline in src/data.py: Added generate_instance, isotropic bounding-box normalize_coords, shared extract_step_features (4K + 2 = 34 features for K = 8), build_examples, train-only fit_scaler / apply_scaler / save_scaler / load_scaler (preserving binary masks), and build_dataset with strictly instance-disjoint train/val/test splits.

  
Wrote the downstream data contract and unit tests: Documented the full API, shapes, dtypes, feature columns, mask/padding rules, scaler path, and test-only usage of the 100-city dataset in docs/data_contract.md, and created 13 unit tests in tests/test_data.py.

  
Generated figures, ran tests, logged AI usage, and staged owned files: Ran python -m src.data to save results/scaler.json and generate reference_tour_n20.png and given_100_reference_tour.png, ran all 13 tests (OK), appended row 02 to AI_LOG.md, and staged the tracked files with git add (see Git note under How to verify it — git commit stopped on unconfigured Git author identity).

  
2. Files created or changed

  
src/solvers.py — Reference TSP solvers (solve_held_karp, solve_nearest_neighbour, two_opt, solve_nn_two_opt, solve_reference_tour, solve_brute_force) and unified tour_length.

  
src/data.py — CSV verification, Classical MDS reconstruction, synthetic instance generator, isotropic normalization, 4K+2=34 step feature extraction, instance-split dataset builder, train-only scaler utilities, and tour plotting.

  
tests/test_data.py — 13 unittest tests covering tour validity, Held-Karp vs brute force at n=7, feature shape/padding/skip counting, scale/translation invariance, zero split leakage, CSV validation, and MDS reconstruction accuracy.

  
docs/data_contract.md — Exact function signatures, array shapes/dtypes, feature column order, padding/mask rules, scaler usage, and test-only 100-city usage contract for teammates.

  
results/scaler.json — Saved training-set mean and std parameters for continuous columns 0..25 (K=8, feature_dim=34).

  
results/figures/reference_tour_n20.png — Plot of a synthetic n=20 (seed=42) NN + 2-opt reference tour (length = 3.4287). (Ignored by .gitignore.)

  
results/figures/given_100_reference_tour.png — Plot of the given 100-city MDS layout with the NN + 2-opt reference tour (length = 831.64). (Ignored by .gitignore.)

  
AI_LOG.md — Appended row 02 pointing to ai_logs/prompt_02.md.

  
3. How it works
Given dataset verification & Classical MDS

  
Verified CSV checks on data/tsp_data_100_distance_matrix.csv:
  
  

  
Shape: (100, 100), 0 NaNs, row labels strictly equal column labels (City_0 .. City_99).

  
Exact symmetry (max |D - D.T| = 0.00e+00) and exact zero diagonal (max |diag| = 0.00e+00).

  
Off-diagonal min / max: 0.63 / 126.80.

  
Triangle inequality (
𝐷
𝑖
𝑗
≤
𝐷
𝑖
𝑘
+
𝐷
𝑘
𝑗
D
ij
	​

≤D
ik
	​

+D
kj
	​

 for 
𝑖
≠
𝑗
,
𝑘
∉
{
𝑖
,
𝑗
}
i

=j,k∈
/
{i,j}): at tolerance 1e-9, there are 113 unordered violations (226 ordered) out of 485,100 unordered triples, with max excess 0.0100 (one step in the 2nd decimal place from rounding Euclidean distances to 2 decimals). Note: using strict > 0 without tolerance picks up an additional 148 pure IEEE-754 floating-point representation residuals around 
3.55
×
10
−
15
3.55×10
−15
.

  

  
Classical MDS (reconstruct_coordinates_mds): Computes the doubly centered Gram matrix 
𝐵
=
−
1
2
𝐽
𝐷
2
𝐽
B=−
2
1
	​

JD
2
J where 
𝐽
=
𝐼
−
1
𝑛
11
𝑇
J=I−
n
1
	​

11
T
, eigendecomposes 
𝐵
B, and takes 
𝑋
=
[
𝑣
1
𝜆
1
,
𝑣
2
𝜆
2
]
X=[v
1
	​

λ
1
	​

	​

,v
2
	​

λ
2
	​

	​

] from the top 2 eigenvalues (89539.71 and 83130.59; 3rd eigenvalue drops to 3.41).
  
  

  
Variance explained: 0.999611 (99.96%) over positive eigenvalues (0.999222 over 
∣
𝜆
∣
∣λ∣).

  
Pairwise distance error: max 0.007243, mean off-diagonal 0.002484, mean overall 0.002459 — confirming the CSV is a 2D Euclidean layout rounded to 2 decimal places.

  
Why rotation/reflection/translation ambiguity is fine: Distances are invariant to rigid motions (Euclidean isometries). Because our candidate features use relative (dx, dy) and distances, candidate ordering and distances are preserved; the MLP trains on i.i.d. isotropic unit-square layouts so any orientation of the 100-city test layout is valid, while tour lengths are always scored using the original distance matrix (given.dist_matrix), not the MDS coordinates.

  
Given 100-city reference tour (original matrix): Nearest-Neighbour from City_0 gives 991.46; NN + 2-opt reduces this to 831.64 (a 16.1% reduction), with 0 / 99 skipped steps at K=8.

  

  
Per-instance normalization & limits

  
normalize_coords(coords) translates mins to (0, 0) and divides both 
𝑥
x and 
𝑦
y by the single bounding-box scalar scale = max(x_max - x_min, y_max - y_min), mapping every layout into [0, 1]^2 while preserving aspect ratios, angles, and nearest-neighbour rankings. Multiplying coordinates by 100 (and/or translating them) yields identical normalized features (verified to atol=1e-12).

  
Limits of this rule: (1) An axis-aligned bounding box is rotation-dependent—rotating a unit square by 
45
∘
45
∘
 grows scale by 
2
≈
1.414
2
	​

≈1.414 (our MDS coordinates span [118.78, 124.29] even though the unrotated layout likely sat in [0, 100]^2$); (2) small-$n$ synthetic samples in[0, 1)^2` have slightly smaller empirical bounding boxes than 
𝑛
=
100
n=100; (3) normalization discards physical units, so tour length reporting must always use unnormalized coordinates or the original distance matrix.

  
Reference solvers (src/solvers.py)

  
solve_held_karp (n <= 12): Exact bitmask DP over dp[mask, last] fixing start=0, running in 
𝑂
(
𝑛
2
2
𝑛
−
1
)
O(n
2
2
n−1
) time and 
𝑂
(
𝑛
2
𝑛
−
1
)
O(n2
n−1
) space.

  
solve_nn_two_opt (n > 12): Greedy nearest-neighbour (
𝑂
(
𝑛
2
)
O(n
2
)) followed by first-improvement 2-opt (
𝑂
(
𝑛
2
)
O(n
2
) per pass, 
𝑂
(
𝑃
𝑛
2
)
O(Pn
2
) over 
𝑃
P passes), keeping tour[0] fixed and breaking distance ties deterministically by lowest city index.

  
Step features, padding, mask, and train-only scaling (4K + 2 = 34)

  
At each of the n - 1 steps along a tour, extract_step_features finds up to K = 8 nearest unvisited cities sorted by (distance, city_index):
  
  

  
0..23 (3K): [cand_j_dx, cand_j_dy, cand_j_dist] for j = 0..7 (relative to current_city, 0.0 if padded).

  
24: dist_to_start (normalized distance from current_city to tour[0]).

  
25: fraction_visited (num_visited / n).

  
26..33 (K): binary validity mask_0..mask_7 (1.0 for real candidate, 0.0 for padded slot).

  
Total dimension: 
3
(
8
)
+
1
+
1
+
8
=
34
3(8)+1+1+8=34.

  

  
Why put the mask in the input: When fewer than K unvisited cities remain, missing slots are zero-padded with mask_j = 0.0. Putting the mask into X keeps src/mlp.py as a clean standard classifier with zero custom masking logic during training or backprop; only src/rollout.py needs to mask invalid logits (mask == 0) at inference time.

  
Train-only standardization: build_dataset splits instance_ids into train / val / test (70% / 15% / 15%) first, fits mean and std strictly on X_train[:, :26], and transforms X_train, X_val, X_test while leaving columns 26..33 untouched so the 0/1 masks remain exact binary flags (and constant mask_0 == 1.0 never divides by zero).

  
Test-only guarantee for the given 100-city instance: data/tsp_data_100_distance_matrix.csv is never passed into build_dataset or fit_scaler; it only enters build_examples + apply_scaler (and later rollout) as an unseen test instance.

  
Generated tour figures

  
reference_tour_n20.png: Plots 20 random unit-square cities (seed=42) numbered 0..19 with City 0 starred and a red arrow indicating the first edge; NN + 2-opt produces a clean non-crossing loop of length 3.4287.

  
given_100_reference_tour.png: Plots the 100 MDS-reconstructed cities with City 0 starred and the non-crossing NN + 2-opt tour solved on the original distance matrix (length = 831.64 vs NN baseline 991.46).

  
4. Why you made these choices (alternatives considered)

  
Isotropic max(width, height) scaling vs per-axis min-max scaling: Independent 
𝑥
x and 
𝑦
y min-max scaling would stretch rectangular point clouds, distorting Euclidean angles and breaking consistency between (dx, dy) and dist. Shared scalar division preserves geometry.

  
Excluding mask_0..mask_7 from standardization vs scaling all 34 columns: Standardizing binary flags turns {0, 1} into arbitrary floats and divides by zero on mask_0 (which is always 1.0). Slicing continuous columns 0..25 keeps masks exact.

  
Input mask + rollout-time logit masking vs masking inside MLP: Keeps the MLP module purely general-purpose (linear + ReLU + softmax cross-entropy) and decouples routing constraints into rollout.py.

  
Single-start NN + 2-opt (start=0) vs multi-start 2-opt: Keeps synthetic data generation fast and mirrors a single greedy+local-search baseline (831.64 on the given CSV; multi-start across all 100 starts reaches 815.66 in ~1s).

  
JSON scaler (results/scaler.json) vs .npz: JSON is plain-text inspectable and stores column index metadata cleanly alongside mean and std.

  
unittest vs pytest: .venv only contains numpy, matplotlib, pandas, and scipy; unittest runs natively in .venv and is also pytest-compatible.

  
5. How to verify it

Run the unit tests:

powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

Expected output (observed): Ran 13 tests in 0.390s followed by OK.

Run the data pipeline script to re-verify the CSV, print synthetic dataset stats, save the scaler, and regenerate figures:

powershell
.\.venv\Scripts\python.exe -m src.data

Observed output:

text
=== Loaded Given Dataset: data\tsp_data_100_distance_matrix.csv ===
Shape: (100, 100), NaNs: 0
Row == Col labels: True, Symmetric: True (max |D - D.T| = 0.00e+00), Zero diag: True (max |diag| = 0.00e+00)
Off-diagonal min/max: 0.63 / 126.80
Triangle inequality violations (tol=1e-9): 113 unordered / 226 ordered (out of 485100 unordered triples; max excess = 0.0100)
MDS top-2 eigenvalues: [89539.70541584058, 83130.5930150959] (variance explained over positive eigvals = 0.999611, over |eigvals| = 0.999222)
MDS distance reconstruction error: max = 0.007243, mean (off-diag) = 0.002484, mean (all) = 0.002459
Given n=100 reference tour (NN + 2-opt, original matrix): length=831.64, examples=(99, 34), skipped=0
=== Synthetic Dataset Statistics ===
Instances: total=400 (train=280, val=60, test=60), n_range=(8, 40), K=8
Examples: total=9336 (train=6476, val=1444, test=1416)
Feature shape (full X): (9336, 34)
Skipped steps (next city beyond K nearest): 50 / 9386 (0.53%)
Class distribution (0..7): {0: 7373, 1: 1013, 2: 455, 3: 232, 4: 107, 5: 71, 6: 57, 7: 28}
Given n=100 test-only scaled feature shape: (99, 34)
Saved figures: results\figures\reference_tour_n20.png, results\figures\given_100_reference_tour.png

Git commit status (important): All 6 tracked files (AI_LOG.md, docs/data_contract.md, results/scaler.json, src/data.py, src/solvers.py, tests/test_data.py) are staged on feature/data-pipeline, but git commit failed with fatal: unable to auto-detect email address because Git user.name and user.email are not configured on this machine. Run these exact commands with your own identity to commit and push:

powershell
git config user.name "Your Name"
git config user.email "your.email@example.com"
git commit -m "Prompt 02: data pipeline, solvers, CSV/MDS loader, data contract, tests"
git push origin feature/data-pipeline
6. What I should know / be careful about

  
Why splitting by instance matters: Step examples from the same TSP tour share the same city layout, bounding-box scale, and overlapping unvisited neighbourhoods. Splitting randomly by step would leak layout-specific geometry across train, validation, and test sets, artificially inflating accuracy. Splitting strictly by instance_id ensures unseen layouts at validation/test time.

  
Why class imbalance matters: In the 400-instance dataset, class 0 (nearest unvisited city) is 7,373 / 9,336 (78.97%), while classes 4..7 together are under 2.9%. A trivial majority-class classifier gets ~79% accuracy while behaving purely greedily (nearest-neighbour) at rollout; unweighted cross-entropy will primarily optimize class 0 unless interpreted carefully alongside rollout tour length.

  
What the accuracy ceiling means: Optimal/near-optimal TSP tours do not always pick the nearest neighbour—they avoid crossings and future dead-ends using global structure that local K=8 candidate features only partially capture, so 100% step accuracy is unattainable even with a perfect MLP. Furthermore, 0.53% (50 / 9,386) of synthetic steps jump outside the K=8 nearest candidates and are skipped, creating a structural ceiling on exact tour imitation from K=8 candidates (though 0 / 99 steps were skipped on the given 100-city tour).

  
Why the n=100 2-opt tour is near-optimal, not a proven optimum: Exact Held-Karp DP requires 
𝑂
(
𝑛
2
2
𝑛
−
1
)
O(n
2
2
n−1
) operations, which is completely intractable at 
𝑛
=
100
n=100. NN + 2-opt only guarantees a 2-opt local minimum relative to its starting tour (831.64 from City_0); in fact, running multi-start NN + 2-opt across all 100 starts reaches 815.66, proving 831.64 is not the global optimum.

  
What it means that the given dataset is a single test-only instance: data/tsp_data_100_distance_matrix.csv provides only one fixed layout (99 decision steps), must never touch training, scaling, or hyperparameter choices, and should be treated as a qualitative/benchmark evaluation alongside the multi-instance synthetic test split (remember also that its MDS orientation affects bounding-box scale during normalization).

  
Git & logging reminders: results/figures/*.png exist locally and are excluded from Git by .gitignore. Also save this full prompt and reply to ai_logs/prompt_02.md so the path in AI_LOG.md exists on disk. Note too that .venv uses Python 3.13.14 whereas results/environment.txt recorded 3.12.0.

  
7. What to write in the report about this step

  
The supplied 100x100 symmetric distance matrix (0.63 to 126.80, zero diagonal, 113 unordered rounding-induced triangle-inequality excesses up to 0.01) was verified as a 2D Euclidean layout via Classical MDS, recovering 99.96% of positive-eigenvalue variance with max distance error 0.0072 (mean = 0.0025).

  
Reference tours are generated via exact Held-Karp DP (
𝑂
(
𝑛
2
2
𝑛
−
1
)
O(n
2
2
n−1
)) for 
𝑛
≤
12
n≤12 and nearest-neighbour + 2-opt (
𝑂
(
𝑃
𝑛
2
)
O(Pn
2
)) for 
𝑛
>
12
n>12; on the 100-city benchmark, 2-opt improves the greedy NN baseline from 991.46 to 831.64 (measured on the original distance matrix).

  
Each routing step is encoded as a fixed-size 4K + 2 = 34 feature vector (K = 8 isotropically normalized (dx, dy, dist) candidates, distance to start, visited fraction, and a 0/1 validity mask) so the MLP input size is independent of n and requires no internal masking logic during training.

  
Synthetic instances (400 instances, n in [8, 40], 9,336 step examples, 0.53% skipped beyond top-K) are split strictly by instance ID (70/15/15) and standardized on continuous features 0..25 using training statistics only, while the given 100-city instance is strictly held out for final test evaluation.

  
8. Suggested next step

Configure your Git user.name / user.email, commit and push feature/data-pipeline, save this transcript to ai_logs/prompt_02.md, and share docs/data_contract.md with the team members implementing src/mlp.py, src/optimizers.py, src/train.py, and src/rollout.py.