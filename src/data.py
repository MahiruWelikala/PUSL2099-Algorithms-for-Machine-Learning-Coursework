"""Load city instances, reconstruct 2D layouts via MDS, and build step-level datasets.

Responsibilities:
- Parse and verify the supplied 100-city distance matrix CSV without altering it.
- Reconstruct 2D coordinates via Classical Metric MDS for features and plotting.
- Generate synthetic unit-square TSP instances and normalize coordinates isotropically.
- Extract fixed-dimension (4*K + 2 = 34 for K=8) candidate-step features and labels.
- Build instance-disjoint train/validation/test datasets with train-only scaling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.solvers import (
    EXACT_SOLVER_MAX_N,
    pairwise_distance_matrix,
    solve_nearest_neighbour,
    solve_reference_tour,
    tour_length,
    validate_tour,
)

DEFAULT_K = 8
DEFAULT_GIVEN_DATASET_PATH = Path("data/tsp_data_100_distance_matrix.csv")
DEFAULT_SCALER_PATH = Path("results/scaler.json")
DEFAULT_FIGURES_DIR = Path("results/figures")


class GivenDataset(NamedTuple):
    """Container returned by load_given_dataset for the supplied TSP benchmark."""

    dist_matrix: np.ndarray
    coords: np.ndarray
    labels: list[str]


def feature_dim(K: int = DEFAULT_K) -> int:
    """Return the exact input feature dimension 4*K + 2 for a given candidate count K."""
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}.")
    return 4 * K + 2


def feature_names(K: int = DEFAULT_K) -> list[str]:
    """Return ordered column names for the 4*K + 2 step-level feature vector."""
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}.")
    names: list[str] = []
    for idx in range(K):
        names.extend([f"cand_{idx}_dx", f"cand_{idx}_dy", f"cand_{idx}_dist"])
    names.extend(["dist_to_start", "fraction_visited"])
    for idx in range(K):
        names.append(f"mask_{idx}")
    return names


def validate_distance_matrix(
    dist_matrix: np.ndarray,
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    triangle_tol: float = 1e-9,
) -> dict[str, Any]:
    """Verify structural and metric properties of a distance matrix.

    Checks square shape, NaNs/non-finite entries, label equality, symmetry, zero
    diagonal, off-diagonal bounds, and triangle-inequality violations above
    `triangle_tol` (using a tolerance prevents IEEE-754 binary float noise on
    exact decimal sums from being miscounted as violations).

    Args:
        dist_matrix: 2D array of pairwise distances.
        row_labels: Optional row index labels to compare with `col_labels`.
        col_labels: Optional column header labels.
        triangle_tol: Numerical tolerance for D[i, j] > D[i, k] + D[k, j] + tol.

    Returns:
        Dictionary of verification metrics.

    Raises:
        ValueError: If the matrix is non-square, contains NaNs/infs, fails symmetry
            or zero-diagonal checks, or has mismatched row/column labels.
    """
    mat = np.asarray(dist_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square distance matrix, got shape {mat.shape}.")
    n = mat.shape[0]
    if n < 2:
        raise ValueError(f"Distance matrix must have at least 2 cities, got n={n}.")

    nan_count = int(np.isnan(mat).sum())
    if nan_count > 0 or not np.all(np.isfinite(mat)):
        raise ValueError(f"Distance matrix contains non-finite values (NaNs={nan_count}).")

    labels_match = True
    if row_labels is not None and col_labels is not None:
        labels_match = list(row_labels) == list(col_labels)
        if not labels_match:
            raise ValueError("Row labels do not match column labels in distance matrix.")

    max_asymmetry = float(np.max(np.abs(mat - mat.T)))
    is_symmetric = bool(np.allclose(mat, mat.T, atol=1e-9))
    if not is_symmetric:
        raise ValueError(f"Distance matrix is not symmetric (max |D - D.T| = {max_asymmetry}).")

    diag_max_abs = float(np.max(np.abs(np.diag(mat))))
    zero_diagonal = bool(np.allclose(np.diag(mat), 0.0, atol=1e-9))
    if not zero_diagonal:
        raise ValueError(f"Distance matrix diagonal is not zero (max |diag| = {diag_max_abs}).")

    off_mask = ~np.eye(n, dtype=bool)
    off_diag = mat[off_mask]
    min_off_diag = float(off_diag.min())
    max_off_diag = float(off_diag.max())

    # Check triangle inequality D[i, j] <= D[i, k] + D[k, j] for i != j and k not in {i, j}.
    diff = mat[:, :, np.newaxis] - (mat[:, np.newaxis, :] + mat[np.newaxis, :, :])
    valid_triples = np.ones((n, n, n), dtype=bool)
    idx = np.arange(n)
    valid_triples[idx, idx, :] = False
    valid_triples[idx[:, np.newaxis], :, idx[:, np.newaxis]] = False
    valid_triples[:, idx[:, np.newaxis], idx[:, np.newaxis]] = False

    upper_pairs = np.triu(np.ones((n, n), dtype=bool), k=1)[:, :, np.newaxis]
    unordered_excess = diff[valid_triples & upper_pairs]
    ordered_excess = diff[valid_triples]

    tri_viol_unordered = int(np.sum(unordered_excess > triangle_tol))
    tri_viol_ordered = int(np.sum(ordered_excess > triangle_tol))
    max_tri_violation = float(max(0.0, float(unordered_excess.max())))

    return {
        "shape": mat.shape,
        "nan_count": nan_count,
        "labels_match": labels_match,
        "is_symmetric": is_symmetric,
        "max_asymmetry": max_asymmetry,
        "zero_diagonal": zero_diagonal,
        "diag_max_abs": diag_max_abs,
        "min_off_diagonal": min_off_diag,
        "max_off_diagonal": max_off_diag,
        "triangle_violations_unordered": tri_viol_unordered,
        "triangle_violations_ordered": tri_viol_ordered,
        "max_triangle_violation": max_tri_violation,
        "total_unordered_triples": int(unordered_excess.size),
    }


def reconstruct_coordinates_mds(
    dist_matrix: np.ndarray,
    n_components: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reconstruct Euclidean coordinates from a distance matrix via Classical MDS.

    Uses double centering B = -0.5 * J * D^2 * J where J = I - (1/n) * 1 * 1^T,
    followed by eigendecomposition of the symmetric Gram matrix B. Coordinates are
    defined only up to global translation, rotation, and reflection.

    Args:
        dist_matrix: Symmetric (n, n) distance matrix with zero diagonal.
        n_components: Embedding dimension (default 2).

    Returns:
        Tuple of:
            - coords: Reconstructed (n, n_components) float64 coordinate array.
            - mds_info: Dictionary with eigenvalues, variance explained, and distance errors.
    """
    mat = np.asarray(dist_matrix, dtype=np.float64)
    n = mat.shape[0]
    if mat.shape != (n, n):
        raise ValueError(f"Expected square distance matrix, got shape {mat.shape}.")

    # Symmetrize defensively in memory without mutating caller input.
    sym_mat = 0.5 * (mat + mat.T)
    d_sq = sym_mat ** 2

    # Double centering: B = -0.5 * J * D^2 * J maps squared distances to inner products.
    centering = np.eye(n, dtype=np.float64) - np.full((n, n), 1.0 / n, dtype=np.float64)
    gram = -0.5 * centering @ d_sq @ centering
    gram = 0.5 * (gram + gram.T)

    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    top_vals = np.maximum(eigvals[:n_components], 0.0)
    top_vecs = eigvecs[:, :n_components].copy()

    # Fix eigenvector sign deterministically so coordinates are reproducible across platforms.
    for col in range(n_components):
        pivot = int(np.argmax(np.abs(top_vecs[:, col])))
        if top_vecs[pivot, col] < 0.0:
            top_vecs[:, col] *= -1.0

    coords = top_vecs * np.sqrt(top_vals)

    pos_sum = float(np.sum(eigvals[eigvals > 0.0]))
    abs_sum = float(np.sum(np.abs(eigvals)))
    top_sum = float(np.sum(top_vals))
    var_explained_pos = top_sum / pos_sum if pos_sum > 0.0 else 0.0
    var_explained_abs = top_sum / abs_sum if abs_sum > 0.0 else 0.0

    reconstructed_dist = pairwise_distance_matrix(coords)
    abs_err = np.abs(sym_mat - reconstructed_dist)
    off_mask = ~np.eye(n, dtype=bool)

    mds_info = {
        "top_eigenvalues": eigvals[:5].tolist(),
        "min_eigenvalue": float(eigvals[-1]),
        "variance_explained_positive": float(var_explained_pos),
        "variance_explained_abs": float(var_explained_abs),
        "max_distance_error": float(abs_err.max()),
        "mean_distance_error_all": float(abs_err.mean()),
        "mean_distance_error_offdiag": float(abs_err[off_mask].mean()),
    }
    return coords, mds_info


def load_given_dataset(
    path: str | Path = DEFAULT_GIVEN_DATASET_PATH,
    verbose: bool = True,
) -> GivenDataset:
    """Load, verify, and MDS-reconstruct the given 100-city distance matrix CSV.

    Never modifies the CSV on disk. Returns the original distance matrix (for exact
    tour length evaluation), the MDS-reconstructed 2D coordinates (for features and
    visualization), and the ordered city labels.

    Args:
        path: Path to the distance matrix CSV file.
        verbose: If True, prints verification checks and MDS reconstruction metrics.

    Returns:
        GivenDataset(dist_matrix, coords, labels).
    """
    csv_path = Path(path)
    df = pd.read_csv(csv_path, index_col=0)
    row_labels = [str(label) for label in df.index]
    col_labels = [str(label) for label in df.columns]
    dist_matrix = df.to_numpy(dtype=np.float64)

    checks = validate_distance_matrix(dist_matrix, row_labels=row_labels, col_labels=col_labels)
    coords, mds_info = reconstruct_coordinates_mds(dist_matrix, n_components=2)

    if verbose:
        print(f"=== Loaded Given Dataset: {csv_path} ===")
        print(f"Shape: {checks['shape']}, NaNs: {checks['nan_count']}")
        print(
            f"Row == Col labels: {checks['labels_match']}, "
            f"Symmetric: {checks['is_symmetric']} (max |D - D.T| = {checks['max_asymmetry']:.2e}), "
            f"Zero diag: {checks['zero_diagonal']} (max |diag| = {checks['diag_max_abs']:.2e})"
        )
        print(
            f"Off-diagonal min/max: {checks['min_off_diagonal']:.2f} / "
            f"{checks['max_off_diagonal']:.2f}"
        )
        print(
            f"Triangle inequality violations (tol=1e-9): "
            f"{checks['triangle_violations_unordered']} unordered / "
            f"{checks['triangle_violations_ordered']} ordered "
            f"(out of {checks['total_unordered_triples']} unordered triples; "
            f"max excess = {checks['max_triangle_violation']:.4f})"
        )
        print(
            f"MDS top-2 eigenvalues: {mds_info['top_eigenvalues'][:2]} "
            f"(variance explained over positive eigvals = "
            f"{mds_info['variance_explained_positive']:.6f}, "
            f"over |eigvals| = {mds_info['variance_explained_abs']:.6f})"
        )
        print(
            f"MDS distance reconstruction error: max = {mds_info['max_distance_error']:.6f}, "
            f"mean (off-diag) = {mds_info['mean_distance_error_offdiag']:.6f}, "
            f"mean (all) = {mds_info['mean_distance_error_all']:.6f}"
        )

    return GivenDataset(dist_matrix=dist_matrix, coords=coords, labels=col_labels)


def generate_instance(n: int, seed: int | None = None) -> np.ndarray:
    """Generate n random 2D city coordinates uniformly in the unit square [0, 1)^2.

    Args:
        n: Number of cities (>= 2).
        seed: Optional integer seed for NumPy's PCG64 generator.

    Returns:
        Float64 coordinate array of shape (n, 2).
    """
    if n < 2:
        raise ValueError(f"Instance must contain at least 2 cities, got n={n}.")
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float64)


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    """Apply isotropic bounding-box normalization to 2D coordinates.

    Translates the coordinate minimum to (0, 0) and divides BOTH x and y by
    scale = max(x_max - x_min, y_max - y_min). Using a single shared scalar
    preserves aspect ratio, Euclidean angles, and nearest-neighbour ordering,
    while placing synthetic [0, 1]^2 instances and larger layouts (e.g. [0, 100]^2)
    onto the same [0, 1]^2 coordinate scale.

    Args:
        coords: Raw coordinates of shape (n, 2).

    Returns:
        Normalized float64 coordinates of shape (n, 2) inside [0, 1]^2.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected coordinates of shape (n, 2), got {pts.shape}.")
    if pts.shape[0] == 0:
        raise ValueError("Cannot normalize empty coordinate array.")

    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    scale = float(np.max(maxs - mins))
    if scale <= 1e-15:
        return np.zeros_like(pts, dtype=np.float64)
    return (pts - mins) / scale


def extract_step_features(
    norm_coords: np.ndarray,
    current_city: int,
    start_city: int,
    unvisited_cities: Sequence[int] | np.ndarray,
    K: int = DEFAULT_K,
) -> tuple[np.ndarray, list[int]]:
    """Build the 4*K + 2 feature vector for a single routing decision step.

    Shared by both build_examples (training data creation) and future rollout
    inference so training and evaluation features match identically.

    Feature layout (for K=8 -> 34 features):
        [0 .. 3K-1]      : For candidate j in 0..K-1: (dx_j, dy_j, dist_j) relative to current_city.
                           Missing candidates (when fewer than K unvisited remain) are padded with 0.0.
        [3K]             : Euclidean distance from current_city back to start_city.
        [3K + 1]         : Fraction of cities already visited before this move (num_visited / n).
        [3K+2 .. 4K+1]   : Binary validity mask (1.0 for real candidate, 0.0 for padded slot).

    Args:
        norm_coords: Isotropically normalized coordinates of shape (n, 2).
        current_city: Index of the city currently occupied.
        start_city: Index of the tour's starting city.
        unvisited_cities: Collection of currently unvisited city indices.
        K: Maximum candidate slots (default 8).

    Returns:
        Tuple of:
            - features: Float64 vector of shape (4*K + 2,).
            - candidates: Ordered list of up to K candidate city IDs corresponding
              to slots 0 .. len(candidates) - 1.
    """
    n = norm_coords.shape[0]
    unvisited_arr = np.sort(np.asarray(list(unvisited_cities), dtype=np.int64))
    if unvisited_arr.size == 0:
        raise ValueError("Cannot extract step features when no unvisited cities remain.")

    deltas = norm_coords[unvisited_arr] - norm_coords[current_city]
    dists = np.linalg.norm(deltas, axis=1)

    # Stable mergesort breaks equal-distance ties deterministically by sorted city index.
    sort_order = np.argsort(dists, kind="mergesort")[:K]
    cand_indices = unvisited_arr[sort_order]
    cand_deltas = deltas[sort_order]
    cand_dists = dists[sort_order]

    feat = np.zeros(feature_dim(K), dtype=np.float64)
    num_cands = len(cand_indices)
    mask_offset = 3 * K + 2

    for slot in range(num_cands):
        base = 3 * slot
        feat[base] = cand_deltas[slot, 0]
        feat[base + 1] = cand_deltas[slot, 1]
        feat[base + 2] = cand_dists[slot]
        feat[mask_offset + slot] = 1.0

    feat[3 * K] = float(np.linalg.norm(norm_coords[current_city] - norm_coords[start_city]))
    num_visited = n - int(unvisited_arr.size)
    feat[3 * K + 1] = float(num_visited / n)

    return feat, [int(city) for city in cand_indices]


def build_examples(
    coords: np.ndarray,
    tour: Sequence[int] | np.ndarray,
    K: int = DEFAULT_K,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert one city layout and reference tour into step-level (X, y) examples.

    Iterates through all n - 1 decision steps along `tour`. If the reference tour's
    next city does not appear among the K nearest unvisited cities, that step is
    skipped and counted in `skipped_count`.

    Args:
        coords: City coordinates of shape (n, 2).
        tour: Valid reference tour permutation of 0..n-1.
        K: Number of nearest unvisited candidates (default 8).
        normalize: Whether to apply isotropic bounding-box normalization first.

    Returns:
        Tuple of:
            - X: Float64 feature array of shape (m, 4*K + 2).
            - y: Int64 label array of shape (m,) with values in 0..K-1.
            - skipped_count: Number of steps skipped because next_city was beyond top-K.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = pts.shape[0]
    validated_tour = validate_tour(tour, n)
    proc_coords = normalize_coords(pts) if normalize else pts

    start_city = validated_tour[0]
    visited = np.zeros(n, dtype=bool)
    visited[start_city] = True

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []
    skipped_count = 0

    for step in range(n - 1):
        current_city = validated_tour[step]
        next_city = validated_tour[step + 1]
        unvisited_cities = np.flatnonzero(~visited)

        step_feat, candidates = extract_step_features(
            proc_coords,
            current_city=current_city,
            start_city=start_city,
            unvisited_cities=unvisited_cities,
            K=K,
        )

        if next_city in candidates:
            features_list.append(step_feat)
            labels_list.append(candidates.index(next_city))
        else:
            skipped_count += 1

        visited[next_city] = True

    dim = feature_dim(K)
    if not features_list:
        return np.empty((0, dim), dtype=np.float64), np.empty((0,), dtype=np.int64), skipped_count

    X = np.vstack(features_list).astype(np.float64)
    y = np.asarray(labels_list, dtype=np.int64)
    return X, y, skipped_count


def fit_scaler(X_train: np.ndarray, K: int = DEFAULT_K) -> dict[str, Any]:
    """Fit z-score standardization statistics on training continuous features only.

    The K binary mask columns (indices 3*K + 2 .. 4*K + 1) are explicitly excluded
    from standardization so their exact 0.0 / 1.0 values are preserved (and constant
    mask columns like mask_0 never trigger division by zero).

    Args:
        X_train: Training feature array of shape (N_train, 4*K + 2).
        K: Candidate count matching X_train's feature layout.

    Returns:
        JSON-serializable scaler parameter dictionary.
    """
    dim = feature_dim(K)
    arr = np.asarray(X_train, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"Expected X_train of shape (N, {dim}), got {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError("Cannot fit scaler on zero training examples.")

    num_continuous = 3 * K + 2
    continuous_indices = list(range(num_continuous))
    mask_indices = list(range(num_continuous, dim))

    cont_values = arr[:, continuous_indices]
    mean = cont_values.mean(axis=0)
    std = cont_values.std(axis=0)
    # Guard constant columns (e.g. if all training instances are tiny so outer slots are 0).
    safe_std = np.where(std < 1e-12, 1.0, std)

    return {
        "K": int(K),
        "feature_dim": int(dim),
        "continuous_indices": continuous_indices,
        "mask_indices": mask_indices,
        "mean": mean.tolist(),
        "std": safe_std.tolist(),
    }


def apply_scaler(X: np.ndarray, scaler: dict[str, Any]) -> np.ndarray:
    """Apply saved training-set standardization to continuous columns only.

    Leaves the binary mask columns completely untouched at 0.0 / 1.0. Supports
    both 2D batches (N, D) and single 1D feature vectors (D,).

    Args:
        X: Feature array of shape (N, D) or (D,).
        scaler: Scaler dictionary returned by fit_scaler or load_scaler.

    Returns:
        Standardized float64 copy with the same shape as X.
    """
    arr = np.asarray(X, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[np.newaxis, :]

    expected_dim = int(scaler["feature_dim"])
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(f"Expected feature width {expected_dim}, got shape {X.shape}.")

    scaled = arr.copy()
    if scaled.shape[0] > 0:
        cont_idx = scaler["continuous_indices"]
        mean = np.asarray(scaler["mean"], dtype=np.float64)
        std = np.asarray(scaler["std"], dtype=np.float64)
        scaled[:, cont_idx] = (scaled[:, cont_idx] - mean) / std

    return scaled[0] if was_1d else scaled


def save_scaler(scaler: dict[str, Any], path: str | Path = DEFAULT_SCALER_PATH) -> Path:
    """Save scaler parameters to disk as JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    return out_path


def load_scaler(path: str | Path = DEFAULT_SCALER_PATH) -> dict[str, Any]:
    """Load scaler parameters from a saved JSON file."""
    in_path = Path(path)
    return json.loads(in_path.read_text(encoding="utf-8"))


def _compute_split_counts(
    num_instances: int,
    split_ratios: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Compute exact integer instance counts for train/val/test splits."""
    if num_instances < 3:
        raise ValueError(f"Need at least 3 instances for train/val/test split, got {num_instances}.")
    r_train, r_val, r_test = split_ratios
    if r_train <= 0 or r_val <= 0 or r_test <= 0 or not np.isclose(r_train + r_val + r_test, 1.0):
        raise ValueError(f"split_ratios must be positive and sum to 1.0, got {split_ratios}.")

    n_val = max(1, int(round(num_instances * r_val)))
    n_test = max(1, int(round(num_instances * r_test)))
    n_train = num_instances - n_val - n_test
    if n_train < 1:
        raise ValueError(
            f"Not enough instances ({num_instances}) for non-empty train split with ratios {split_ratios}."
        )
    return n_train, n_val, n_test


def print_dataset_stats(dataset: dict[str, Any]) -> None:
    """Print summary statistics for a built dataset bundle."""
    stats = dataset["stats"]
    print("=== Synthetic Dataset Statistics ===")
    print(
        f"Instances: total={stats['num_instances']} "
        f"(train={stats['split_instances']['train']}, "
        f"val={stats['split_instances']['val']}, "
        f"test={stats['split_instances']['test']}), "
        f"n_range={stats['n_range']}, K={stats['K']}"
    )
    print(
        f"Examples: total={stats['num_examples_total']} "
        f"(train={stats['split_examples']['train']}, "
        f"val={stats['split_examples']['val']}, "
        f"test={stats['split_examples']['test']})"
    )
    print(f"Feature shape (full X): {stats['feature_shape']}")
    print(
        f"Skipped steps (next city beyond K nearest): "
        f"{stats['skipped_count']} / {stats['total_steps']} "
        f"({100.0 * stats['skipped_rate']:.2f}%)"
    )
    print(f"Class distribution (0..{stats['K'] - 1}): {stats['class_distribution']}")


def build_dataset(
    num_instances: int = 400,
    n_range: tuple[int, int] = (8, 40),
    seed: int = 42,
    K: int = DEFAULT_K,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    scaler_path: str | Path | None = DEFAULT_SCALER_PATH,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate synthetic TSP instances, reference tours, and instance-split datasets.

    Splits strictly by instance ID before standardization so no city layout appears
    across multiple splits (preventing data leakage) and validation/test statistics
    never influence the training scaler.

    Args:
        num_instances: Total synthetic instances to generate (>= 3).
        n_range: Inclusive (min_n, max_n) range of city counts per instance.
        seed: Master random seed controlling instance sizes, coordinates, and splits.
        K: Number of nearest unvisited candidates (default 8 -> 34 features).
        split_ratios: Fractions for (train, val, test), summing to 1.0.
        scaler_path: Path to save the training scaler JSON (None skips saving).
        verbose: Whether to print dataset summary statistics.

    Returns:
        Dictionary containing X, y, split arrays, instance IDs per split, scaler, and stats.
    """
    min_n, max_n = n_range
    if min_n < 2 or max_n < min_n:
        raise ValueError(f"Invalid n_range={n_range}; require 2 <= min_n <= max_n.")

    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = _compute_split_counts(num_instances, split_ratios)

    # Shuffle instance IDs so split assignment is independent of instance index.
    shuffled_ids = rng.permutation(num_instances)
    train_inst_set = set(int(i) for i in shuffled_ids[:n_train])
    val_inst_set = set(int(i) for i in shuffled_ids[n_train : n_train + n_val])
    test_inst_set = set(int(i) for i in shuffled_ids[n_train + n_val :])

    split_buckets: dict[str, dict[str, list[np.ndarray]]] = {
        "train": {"X": [], "y": [], "inst": []},
        "val": {"X": [], "y": [], "inst": []},
        "test": {"X": [], "y": [], "inst": []},
    }

    total_skipped = 0
    total_steps = 0
    dim = feature_dim(K)

    for inst_id in range(num_instances):
        n_cities = int(rng.integers(min_n, max_n + 1))
        inst_seed = int(rng.integers(0, 2**31 - 1))
        coords = generate_instance(n_cities, seed=inst_seed)
        tour = solve_reference_tour(coords, exact_threshold=EXACT_SOLVER_MAX_N, start=0)

        X_inst, y_inst, skipped = build_examples(coords, tour, K=K, normalize=True)
        total_skipped += skipped
        total_steps += n_cities - 1

        if inst_id in train_inst_set:
            bucket_name = "train"
        elif inst_id in val_inst_set:
            bucket_name = "val"
        else:
            bucket_name = "test"

        if X_inst.shape[0] > 0:
            split_buckets[bucket_name]["X"].append(X_inst)
            split_buckets[bucket_name]["y"].append(y_inst)
            split_buckets[bucket_name]["inst"].append(
                np.full(X_inst.shape[0], inst_id, dtype=np.int64)
            )

    def _stack_bucket(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bucket = split_buckets[name]
        if not bucket["X"]:
            return (
                np.empty((0, dim), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64),
            )
        return (
            np.vstack(bucket["X"]).astype(np.float64),
            np.concatenate(bucket["y"]).astype(np.int64),
            np.concatenate(bucket["inst"]).astype(np.int64),
        )

    X_train_raw, y_train, train_inst_ids = _stack_bucket("train")
    X_val_raw, y_val, val_inst_ids = _stack_bucket("val")
    X_test_raw, y_test, test_inst_ids = _stack_bucket("test")

    # Fit scaler strictly on training rows; transform all splits without touching mask columns.
    scaler = fit_scaler(X_train_raw, K=K)
    if scaler_path is not None:
        save_scaler(scaler, scaler_path)

    X_train = apply_scaler(X_train_raw, scaler)
    X_val = apply_scaler(X_val_raw, scaler)
    X_test = apply_scaler(X_test_raw, scaler)

    X_all = np.vstack([X_train, X_val, X_test]).astype(np.float64)
    y_all = np.concatenate([y_train, y_val, y_test]).astype(np.int64)
    inst_all = np.concatenate([train_inst_ids, val_inst_ids, test_inst_ids]).astype(np.int64)

    class_counts = np.bincount(y_all, minlength=K)
    class_dist = {int(cls): int(class_counts[cls]) for cls in range(K)}

    stats = {
        "num_instances": int(num_instances),
        "n_range": (int(min_n), int(max_n)),
        "K": int(K),
        "feature_dim": int(dim),
        "feature_shape": X_all.shape,
        "num_examples_total": int(X_all.shape[0]),
        "split_instances": {"train": n_train, "val": n_val, "test": n_test},
        "split_examples": {
            "train": int(X_train.shape[0]),
            "val": int(X_val.shape[0]),
            "test": int(X_test.shape[0]),
        },
        "total_steps": int(total_steps),
        "skipped_count": int(total_skipped),
        "skipped_rate": float(total_skipped / total_steps) if total_steps > 0 else 0.0,
        "class_distribution": class_dist,
    }

    dataset = {
        "X": X_all,
        "y": y_all,
        "instance_ids": inst_all,
        "X_train": X_train,
        "y_train": y_train,
        "train_instance_ids": train_inst_ids,
        "X_val": X_val,
        "y_val": y_val,
        "val_instance_ids": val_inst_ids,
        "X_test": X_test,
        "y_test": y_test,
        "test_instance_ids": test_inst_ids,
        "split_instance_sets": {
            "train": sorted(train_inst_set),
            "val": sorted(val_inst_set),
            "test": sorted(test_inst_set),
        },
        "scaler": scaler,
        "stats": stats,
    }

    if verbose:
        print_dataset_stats(dataset)

    return dataset


def plot_tour(
    coords: np.ndarray,
    tour: Sequence[int] | np.ndarray,
    title: str,
    subtitle: str,
    out_path: str | Path,
    annotate_cities: bool = False,
) -> Path:
    """Plot a closed 2D TSP tour and save it as a PNG figure."""
    pts = np.asarray(coords, dtype=np.float64)
    ordered = np.asarray([*tour, tour[0]], dtype=np.int64)

    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)
    ax.plot(
        pts[ordered, 0],
        pts[ordered, 1],
        color="#1f77b4",
        linewidth=1.6,
        alpha=0.9,
        zorder=1,
        label="Reference tour edges",
    )
    start_city = int(tour[0])
    other_mask = np.arange(len(pts)) != start_city
    ax.scatter(
        pts[other_mask, 0],
        pts[other_mask, 1],
        color="#2c3e50",
        s=36,
        zorder=2,
        label="Cities",
    )
    ax.scatter(
        [pts[start_city, 0]],
        [pts[start_city, 1]],
        color="#d62728",
        marker="*",
        s=190,
        zorder=3,
        label=f"Start city (City {start_city})",
    )

    # Mark first step direction to show tour orientation cleanly.
    second_city = tour[1]
    ax.annotate(
        "",
        xy=(pts[second_city, 0], pts[second_city, 1]),
        xytext=(pts[start_city, 0], pts[start_city, 1]),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.8},
        zorder=4,
    )

    if annotate_cities:
        for idx, (x_val, y_val) in enumerate(pts):
            ax.text(x_val + 0.012, y_val + 0.012, str(idx), fontsize=8, color="#333333")

    ax.set_title(f"{title}\n{subtitle}", fontsize=11, pad=10)
    ax.set_xlabel("x coordinate")
    ax.set_ylabel("y coordinate")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def generate_reference_figures(
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    given_csv_path: str | Path = DEFAULT_GIVEN_DATASET_PATH,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate the n=20 synthetic and n=100 given-dataset reference tour plots."""
    out_dir = Path(figures_dir)

    # 1. Synthetic n=20 reference tour (NN + 2-opt)
    coords_20 = generate_instance(20, seed=seed)
    tour_20 = solve_reference_tour(coords_20, exact_threshold=EXACT_SOLVER_MAX_N, start=0)
    len_20 = tour_length(coords_20, tour_20)
    fig_20 = plot_tour(
        coords_20,
        tour_20,
        title="Synthetic TSP Reference Tour (n = 20, seed = 42)",
        subtitle=f"Solver: Nearest-Neighbour + 2-opt | Tour length = {len_20:.4f} (unit square)",
        out_path=out_dir / "reference_tour_n20.png",
        annotate_cities=True,
    )

    # 2. Given 100-city instance (MDS coordinates for display, ORIGINAL matrix for tour & score)
    given = load_given_dataset(given_csv_path, verbose=False)
    nn_tour_100 = solve_nearest_neighbour(given.dist_matrix, start=0)
    nn_len_100 = tour_length(given.dist_matrix, nn_tour_100)
    tour_100 = solve_reference_tour(given.dist_matrix, exact_threshold=EXACT_SOLVER_MAX_N, start=0)
    len_100 = tour_length(given.dist_matrix, tour_100)
    fig_100 = plot_tour(
        given.coords,
        tour_100,
        title="Given 100-City Reference Tour (MDS Coordinates, Original Matrix Distances)",
        subtitle=(
            f"Solver: NN + 2-opt | Length = {len_100:.2f} "
            f"(NN baseline = {nn_len_100:.2f})"
        ),
        out_path=out_dir / "given_100_reference_tour.png",
        annotate_cities=False,
    )

    return fig_20, fig_100


if __name__ == "__main__":
    given_ds = load_given_dataset(DEFAULT_GIVEN_DATASET_PATH, verbose=True)
    given_tour = solve_reference_tour(given_ds.dist_matrix, start=0)
    given_len = tour_length(given_ds.dist_matrix, given_tour)
    X_given, y_given, skipped_given = build_examples(given_ds.coords, given_tour, K=DEFAULT_K)
    print(
        f"Given n=100 reference tour (NN + 2-opt, original matrix): "
        f"length={given_len:.2f}, examples={X_given.shape}, skipped={skipped_given}"
    )

    dataset = build_dataset(
        num_instances=400,
        n_range=(8, 40),
        seed=42,
        K=DEFAULT_K,
        scaler_path=DEFAULT_SCALER_PATH,
        verbose=True,
    )
    X_given_scaled = apply_scaler(X_given, dataset["scaler"])
    print(f"Given n=100 test-only scaled feature shape: {X_given_scaled.shape}")

    p20, p100 = generate_reference_figures()
    print(f"Saved figures: {p20}, {p100}")
