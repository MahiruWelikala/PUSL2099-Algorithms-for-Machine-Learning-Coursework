# Data Contract (`src/data.py` & `src/solvers.py`)

This document defines the exact interfaces, array shapes, dtypes, feature layout, scaling rules, and test-only evaluation protocol for downstream modules (`src/mlp.py`, `src/optimizers.py`, `src/train.py`, `src/rollout.py`, and `src/plots.py`).

---

## 1. Public API: `src/solvers.py`

Constant: `EXACT_SOLVER_MAX_N = 12`

| Function | Signature | Return Type & Purpose |
|---|---|---|
| `validate_tour` | `validate_tour(tour: Sequence[int] \| np.ndarray, n: int) -> list[int]` | Validates `tour` contains each city `0..n-1` exactly once; raises `ValueError` otherwise. |
| `pairwise_distance_matrix` | `pairwise_distance_matrix(coords: np.ndarray) -> np.ndarray` | `(n, n)` symmetric `float64` Euclidean distance matrix with `0.0` diagonal. |
| `as_distance_matrix` | `as_distance_matrix(dist_or_coords: np.ndarray) -> np.ndarray` | Converts `(n, 2)` coordinates to `(n, n)` distance matrix or validates `(n, n)` distances. |
| `tour_length` | `tour_length(dist_or_coords: np.ndarray, tour: Sequence[int] \| np.ndarray) -> float` | Total closed-cycle length (including return edge `tour[-1] -> tour[0]`) in original units. |
| `solve_brute_force` | `solve_brute_force(dist_or_coords: np.ndarray, start: int = 0) -> list[int]` | Exhaustive exact TSP solver for testing (`n <= 10`). Complexity: $O(n!)$. |
| `solve_held_karp` | `solve_held_karp(dist_or_coords: np.ndarray, start: int = 0) -> list[int]` | Exact bitmask DP solver. Complexity: $O(n^2 2^{n-1})$ time, $O(n 2^{n-1})$ space. |
| `solve_nearest_neighbour` | `solve_nearest_neighbour(dist_or_coords: np.ndarray, start: int = 0) -> list[int]` | Greedy nearest-neighbour heuristic. Complexity: $O(n^2)$. |
| `two_opt` | `two_opt(dist_or_coords: np.ndarray, tour: Sequence[int] \| np.ndarray, max_passes: int \| None = None) -> list[int]` | First-improvement 2-opt local search keeping `tour[0]` fixed. Complexity: $O(n^2)$ per pass, $O(P n^2)$ total. |
| `solve_nn_two_opt` | `solve_nn_two_opt(dist_or_coords: np.ndarray, start: int = 0, max_passes: int \| None = None) -> list[int]` | Nearest-neighbour followed by 2-opt refinement. |
| `solve_reference_tour` | `solve_reference_tour(dist_or_coords: np.ndarray, exact_threshold: int = 12, start: int = 0) -> list[int]` | Dispatches to `solve_held_karp` for `n <= exact_threshold` and `solve_nn_two_opt` for `n > exact_threshold`. |

---

## 2. Public API: `src/data.py`

Constants:
- `DEFAULT_K = 8`
- `DEFAULT_GIVEN_DATASET_PATH = Path("data/tsp_data_100_distance_matrix.csv")`
- `DEFAULT_SCALER_PATH = Path("results/scaler.json")`
- `DEFAULT_FIGURES_DIR = Path("results/figures")`

NamedTuple: `GivenDataset(dist_matrix: np.ndarray, coords: np.ndarray, labels: list[str])`

| Function | Signature | Return Type & Purpose |
|---|---|---|
| `feature_dim` | `feature_dim(K: int = 8) -> int` | Exact input dimension `4 * K + 2` (`34` for `K=8`). |
| `feature_names` | `feature_names(K: int = 8) -> list[str]` | Ordered list of the `4 * K + 2` feature column names. |
| `validate_distance_matrix` | `validate_distance_matrix(dist_matrix: np.ndarray, row_labels: Sequence[str] \| None = None, col_labels: Sequence[str] \| None = None, triangle_tol: float = 1e-9) -> dict[str, Any]` | Verifies shape, NaNs, label match, symmetry, zero diagonal, min/max off-diagonal, and triangle-inequality violations. |
| `reconstruct_coordinates_mds` | `reconstruct_coordinates_mds(dist_matrix: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, dict[str, Any]]` | Classical MDS (`double centering` + top eigenvectors); returns `(coords, mds_info)`. |
| `load_given_dataset` | `load_given_dataset(path: str \| Path = DEFAULT_GIVEN_DATASET_PATH, verbose: bool = True) -> GivenDataset` | Reads the CSV read-only, runs validation & MDS, returns `GivenDataset(dist_matrix, coords, labels)`. |
| `generate_instance` | `generate_instance(n: int, seed: int \| None = None) -> np.ndarray` | Uniformly samples `(n, 2)` coordinates in `[0, 1)^2` (`float64`). |
| `normalize_coords` | `normalize_coords(coords: np.ndarray) -> np.ndarray` | Isotropic bounding-box normalization `(coords - mins) / max(width, height)` into `[0, 1]^2`. |
| `extract_step_features` | `extract_step_features(norm_coords: np.ndarray, current_city: int, start_city: int, unvisited_cities: Sequence[int] \| np.ndarray, K: int = 8) -> tuple[np.ndarray, list[int]]` | Builds one `(4*K + 2,)` feature vector plus the ordered list of up to `K` candidate city IDs (shared by training and rollout). |
| `build_examples` | `build_examples(coords: np.ndarray, tour: Sequence[int] \| np.ndarray, K: int = 8, normalize: bool = True) -> tuple[np.ndarray, np.ndarray, int]` | Extracts `(X, y, skipped_count)` along `tour`. |
| `fit_scaler` | `fit_scaler(X_train: np.ndarray, K: int = 8) -> dict[str, Any]` | Fits mean/std on continuous columns `0..3K+1` of `X_train` only. |
| `apply_scaler` | `apply_scaler(X: np.ndarray, scaler: dict[str, Any]) -> np.ndarray` | Standardizes continuous columns `(N, D)` or `(D,)` while keeping mask columns `3K+2..4K+1` at `0.0 / 1.0`. |
| `save_scaler` | `save_scaler(scaler: dict[str, Any], path: str \| Path = DEFAULT_SCALER_PATH) -> Path` | Writes scaler dictionary as JSON. |
| `load_scaler` | `load_scaler(path: str \| Path = DEFAULT_SCALER_PATH) -> dict[str, Any]` | Loads scaler dictionary from JSON. |
| `print_dataset_stats` | `print_dataset_stats(dataset: dict[str, Any]) -> None` | Prints split counts, feature shape, skipped count, and class histogram. |
| `build_dataset` | `build_dataset(num_instances: int = 400, n_range: tuple[int, int] = (8, 40), seed: int = 42, K: int = 8, split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15), scaler_path: str \| Path \| None = DEFAULT_SCALER_PATH, verbose: bool = True) -> dict[str, Any]` | Builds instance-disjoint train/val/test splits, standardizes with train stats, saves scaler, and returns the dataset bundle. |
| `plot_tour` | `plot_tour(coords: np.ndarray, tour: Sequence[int] \| np.ndarray, title: str, subtitle: str, out_path: str \| Path, annotate_cities: bool = False) -> Path` | Saves a 2D closed-tour figure. |
| `generate_reference_figures` | `generate_reference_figures(figures_dir: str \| Path = DEFAULT_FIGURES_DIR, given_csv_path: str \| Path = DEFAULT_GIVEN_DATASET_PATH, seed: int = 42) -> tuple[Path, Path]` | Generates `reference_tour_n20.png` and `given_100_reference_tour.png`. |

---

## 3. Shapes, Dtypes, and Candidate Count `K`

- **`K = 8`** nearest unvisited cities per step (sorted ascending by Euclidean distance; ties broken deterministically by ascending city ID).
- **Input feature dimension:** `4 * K + 2 = 34`.
- **`X` (and `X_train`, `X_val`, `X_test`):** `np.ndarray`, shape `(N_split, 34)`, dtype `np.float64`.
- **`y` (and `y_train`, `y_val`, `y_test`):** `np.ndarray`, shape `(N_split,)`, dtype `np.int64`, integer class labels in `{0, 1, ..., 7}` denoting which candidate slot `0..K-1` the reference tour chooses next.
- **`train_instance_ids`, `val_instance_ids`, `test_instance_ids`:** `np.ndarray`, shape `(N_split,)`, dtype `np.int64`. Instance ID sets are strictly disjoint across splits (`train`, `val`, `test`) to prevent data leakage.
- **`"X"` and `"y"` in the returned dict:** Vertical concatenation of the standardized `train`, `val`, and `test` splits (`(N_total, 34)` `float64` and `(N_total,)` `int64`).

---

## 4. Feature Column Order (`34` columns for `K = 8`)

All coordinate-based features are computed **after** `normalize_coords(coords)` maps the instance isotropically into `[0, 1]^2`.

| Column Indices | Count | Name(s) | Description | Standardized? |
|---|---:|---|---|---|
| `0 .. 23` | `24` (`3K`) | `cand_{j}_dx`, `cand_{j}_dy`, `cand_{j}_dist` for `j = 0..7` | Relative offset `(cand_x - curr_x, cand_y - curr_y)` and Euclidean distance to the `j`-th nearest unvisited city; `0.0` if padded. | **Yes** (train mean/std) |
| `24` | `1` | `dist_to_start` | Normalized Euclidean distance from `current_city` back to `tour[0]` (`0.0` on step 0). | **Yes** (train mean/std) |
| `25` | `1` | `fraction_visited` | `num_visited / n` before the current decision (starts at `1 / n`, ends at `(n - 1) / n`). | **Yes** (train mean/std) |
| `26 .. 33` | `8` (`K`) | `mask_0 .. mask_7` | `1.0` if candidate slot `j` corresponds to a real unvisited city, `0.0` if padded. | **No** (stays exact `0.0 / 1.0`) |

---

## 5. Padding and Mask Rules

1. When `u < K` unvisited cities remain (which occurs on the last `K - 1` steps of every tour, or whenever `n <= K`), slots `0 .. u - 1` hold real unvisited cities sorted by distance and receive `mask_j = 1.0`.
2. Missing slots `u .. K - 1` are **zero-padded** (`dx = 0.0`, `dy = 0.0`, `dist = 0.0`) and receive `mask_j = 0.0`.
3. **Why the mask is in `X` and not inside the MLP:** Passing `mask_0..mask_7` as input features lets `src/mlp.py` stay a pure standard MLP (`Linear -> ReLU -> ... -> Linear -> Softmax`) with zero routing-specific masking branches during training or backpropagation. Because every training label `y` strictly points to a valid candidate (`mask_y == 1.0`), invalid candidates only need to be masked (`logits[mask == 0] = -inf`) at **rollout time** in `src/rollout.py` so the decoded tour never selects a padded slot.

---

## 6. Scaler Location and Application

- **Saved file:** `results/scaler.json` (written automatically by `build_dataset(..., scaler_path=DEFAULT_SCALER_PATH)`).
- **Contents:** `K`, `feature_dim`, `continuous_indices` (`0..25`), `mask_indices` (`26..33`), `mean` (26 floats from `X_train` only), and `std` (26 floats from `X_train` only, with near-zero std `< 1e-12` guarded to `1.0`).
- **How to apply during training or rollout:**
  ```python
  from src.data import load_scaler, apply_scaler

  scaler = load_scaler("results/scaler.json")
  X_scaled = apply_scaler(X_raw, scaler)  # works for (N, 34) or single step (34,)
  ```
- **Why mask columns are excluded from scaling:** Standardizing `0/1` indicators would distort binary semantics and cause division by zero on `mask_0`, which is always `1.0` across all valid training steps.

---

## 7. Loading and Using the Given 100-City Instance (TEST-ONLY)

`data/tsp_data_100_distance_matrix.csv` is strictly a **held-out test instance** and must **never** be used for training, validation, fitting the scaler, or choosing hyperparameters.

```python
from src.data import load_given_dataset, build_examples, load_scaler, apply_scaler
from src.solvers import solve_reference_tour, tour_length

# 1. Load original distance matrix + MDS 2D coordinates + labels (CSV stays unmodified)
given = load_given_dataset("data/tsp_data_100_distance_matrix.csv", verbose=False)

# 2. Reference tour (NN + 2-opt) and exact score MUST use given.dist_matrix (original units)
ref_tour = solve_reference_tour(given.dist_matrix, start=0)
ref_len = tour_length(given.dist_matrix, ref_tour)  # 831.64

# 3. Features use given.coords (normalized inside build_examples) + saved train scaler
X_test100_raw, y_test100, skipped = build_examples(given.coords, ref_tour, K=8)
scaler = load_scaler("results/scaler.json")
X_test100 = apply_scaler(X_test100_raw, scaler)  # shape (99, 34)
```

For MLP rollout on the 100-city instance in `src/rollout.py`, compute per-step features with `extract_step_features(normalize_coords(given.coords), current_city, start_city, unvisited_cities, K=8)`, scale with `apply_scaler(feat, scaler)`, mask invalid logits where `feat[26:] == 0`, pick the candidate city `candidates[pred_idx]`, and score the completed tour using `tour_length(given.dist_matrix, rollout_tour)`.

---

## 8. Short Example: Calling `build_dataset`

```python
from src.data import build_dataset

bundle = build_dataset(
    num_instances=400,
    n_range=(8, 40),
    seed=42,
    K=8,
)

X_train, y_train = bundle["X_train"], bundle["y_train"]  # (N_train, 34) float64, (N_train,) int64
X_val, y_val = bundle["X_val"], bundle["y_val"]        # (N_val, 34) float64, (N_val,) int64
X_test, y_test = bundle["X_test"], bundle["y_test"]    # (N_test, 34) float64, (N_test,) int64
```
