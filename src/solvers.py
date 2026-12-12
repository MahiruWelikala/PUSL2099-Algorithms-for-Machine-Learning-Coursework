"""Reference TSP tour solvers and tour evaluation utilities.

Provides exact dynamic programming (Held-Karp) for small instances (n <= 12),
a greedy nearest-neighbour heuristic, 2-opt local search refinement, and a
unified tour_length evaluator supporting both 2D coordinates and distance matrices.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

EXACT_SOLVER_MAX_N = 12


def validate_tour(tour: Sequence[int] | np.ndarray, n: int) -> list[int]:
    """Validate that a tour visits each city 0..n-1 exactly once.

    Args:
        tour: Sequence of city indices representing a closed tour order.
        n: Expected number of cities.

    Returns:
        Validated tour as a Python list of integers.

    Raises:
        ValueError: If length != n, indices are out of range, or cities repeat.
    """
    tour_list = [int(city) for city in tour]
    if len(tour_list) != n:
        raise ValueError(f"Tour length {len(tour_list)} does not match number of cities {n}.")
    if set(tour_list) != set(range(n)):
        raise ValueError(f"Tour must contain each city 0..{n - 1} exactly once.")
    return tour_list


def pairwise_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute the symmetric Euclidean pairwise distance matrix from 2D coordinates.

    Time complexity: O(n^2). Space complexity: O(n^2).

    Args:
        coords: Array of shape (n, 2) containing 2D city coordinates.

    Returns:
        Symmetric float64 array of shape (n, n) with exact zeros on the diagonal.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected coordinates of shape (n, 2), got {pts.shape}.")
    diffs = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dist_matrix, 0.0)
    return dist_matrix


def _is_coordinate_array(arr: np.ndarray) -> bool:
    """Disambiguate whether a 2D array represents (n, 2) coordinates or (n, n) distances."""
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array (coords or distance matrix), got shape {arr.shape}.")
    rows, cols = arr.shape
    if rows == 0:
        raise ValueError("Input array must contain at least one city.")
    if rows != cols:
        if cols == 2:
            return True
        raise ValueError(
            f"Array shape {arr.shape} is neither square (n, n) nor coordinates (n, 2)."
        )
    # Square matrix: unambiguous except for n == 2 where (2, 2) could be either.
    if rows == 2:
        is_dist = (
            np.allclose(np.diag(arr), 0.0, atol=1e-12)
            and np.allclose(arr, arr.T, atol=1e-12)
            and bool(np.all(arr >= -1e-12))
        )
        return not is_dist
    return False


def as_distance_matrix(dist_or_coords: np.ndarray) -> np.ndarray:
    """Convert (n, 2) coordinates to a distance matrix, or validate an (n, n) matrix.

    Args:
        dist_or_coords: Either (n, 2) city coordinates or (n, n) distance matrix.

    Returns:
        Float64 distance matrix of shape (n, n).
    """
    arr = np.asarray(dist_or_coords, dtype=np.float64)
    if _is_coordinate_array(arr):
        return pairwise_distance_matrix(arr)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Distance matrix contains non-finite values.")
    return arr.copy()


def tour_length(dist_or_coords: np.ndarray, tour: Sequence[int] | np.ndarray) -> float:
    """Compute the closed TSP tour length from either coordinates or a distance matrix.

    Includes the return edge from tour[-1] back to tour[0].

    Time complexity: O(n) for both (n, 2) coordinate arrays and (n, n) distance matrices.
    Space complexity: O(n).

    Args:
        dist_or_coords: City coordinates of shape (n, 2) or distance matrix of shape (n, n).
        tour: Permutation of 0..n-1 specifying the tour visit order.

    Returns:
        Total closed tour length as a Python float.
    """
    arr = np.asarray(dist_or_coords, dtype=np.float64)
    is_coords = _is_coordinate_array(arr)
    n = arr.shape[0]
    validated = validate_tour(tour, n)
    if n <= 1:
        return 0.0

    idx = np.asarray(validated, dtype=np.int64)
    nxt = np.roll(idx, -1)
    if is_coords:
        segment_vecs = arr[nxt] - arr[idx]
        return float(np.linalg.norm(segment_vecs, axis=1).sum())
    return float(arr[idx, nxt].sum())


def solve_brute_force(dist_or_coords: np.ndarray, start: int = 0) -> list[int]:
    """Find an exact optimal TSP tour by exhaustive permutation search (testing helper).

    Fixes the starting city to eliminate redundant cyclic rotations. Restricted to
    small instances (n <= 10) because factorial growth makes larger n intractable.

    Time complexity: O(n * (n - 1)!) = O(n!).
    Space complexity: O(n) (or O(n^2) if computing distances from coordinates).

    Args:
        dist_or_coords: Coordinates of shape (n, 2) or distance matrix of shape (n, n).
        start: Fixed starting city index in 0..n-1.

    Returns:
        Optimal tour starting at `start`.
    """
    dist_matrix = as_distance_matrix(dist_or_coords)
    n = dist_matrix.shape[0]
    if not (0 <= start < n):
        raise ValueError(f"start city {start} out of range for n={n}.")
    if n > 10:
        raise ValueError(f"solve_brute_force is limited to n <= 10 (got n={n}).")
    if n == 1:
        return [start]

    others = [city for city in range(n) if city != start]
    best_tour: list[int] | None = None
    best_cost = np.inf

    for perm in itertools.permutations(others):
        # For symmetric TSP, reversing a permutation yields the same cycle length;
        # skipping reverse duplicates cuts runtime in half when perm[0] > perm[-1].
        if len(perm) > 1 and perm[0] > perm[-1]:
            continue
        candidate = [start, *perm]
        cost = tour_length(dist_matrix, candidate)
        if cost < best_cost:
            best_cost = cost
            best_tour = candidate

    assert best_tour is not None
    return best_tour


def solve_held_karp(dist_or_coords: np.ndarray, start: int = 0) -> list[int]:
    """Solve the TSP exactly using the Held-Karp bitmask dynamic programming algorithm.

    State dp[mask, last] stores the minimum path cost starting at `start`, visiting the
    subset of non-start cities encoded by `mask`, and ending at non-start index `last`.

    Time complexity: O(n^2 * 2^(n - 1)) = O(n^2 * 2^n).
    Space complexity: O(n * 2^(n - 1)) = O(n * 2^n).

    Args:
        dist_or_coords: Coordinates of shape (n, 2) or distance matrix of shape (n, n).
        start: Fixed starting city index in 0..n-1.

    Returns:
        Exact minimum-length tour starting at `start`.
    """
    dist_matrix = as_distance_matrix(dist_or_coords)
    n = dist_matrix.shape[0]
    if not (0 <= start < n):
        raise ValueError(f"start city {start} out of range for n={n}.")
    if n == 1:
        return [start]
    if n == 2:
        other = 1 - start
        return [start, other]

    others = np.array([city for city in range(n) if city != start], dtype=np.int64)
    m = len(others)
    num_masks = 1 << m

    # dp[mask, k] = shortest path from `start` through subset `mask`, ending at others[k].
    dp = np.full((num_masks, m), np.inf, dtype=np.float64)
    parent = np.full((num_masks, m), -1, dtype=np.int32)

    for k in range(m):
        dp[1 << k, k] = dist_matrix[start, others[k]]

    # Iterating masks in ascending integer order ensures every strict submask
    # (mask ^ (1 << last)) has already been solved before mask is evaluated.
    for mask in range(1, num_masks):
        for last in range(m):
            bit = 1 << last
            if not (mask & bit):
                continue
            prev_mask = mask ^ bit
            if prev_mask == 0:
                continue

            city_last = others[last]
            candidate_costs = dp[prev_mask] + dist_matrix[others, city_last]
            best_prev = int(np.argmin(candidate_costs))
            dp[mask, last] = candidate_costs[best_prev]
            parent[mask, last] = best_prev

    full_mask = num_masks - 1
    closing_costs = dp[full_mask] + dist_matrix[others, start]
    last_idx = int(np.argmin(closing_costs))

    reversed_path: list[int] = []
    mask = full_mask
    while last_idx != -1:
        reversed_path.append(int(others[last_idx]))
        prev_idx = int(parent[mask, last_idx])
        mask ^= 1 << last_idx
        last_idx = prev_idx

    reversed_path.reverse()
    return [start, *reversed_path]


def solve_nearest_neighbour(dist_or_coords: np.ndarray, start: int = 0) -> list[int]:
    """Construct a greedy TSP tour by always moving to the nearest unvisited city.

    Ties are broken deterministically in favour of the lowest city index.

    Time complexity: O(n^2) (n - 1 steps, each scanning n candidate distances).
    Space complexity: O(n) auxiliary space (O(n^2) if distance matrix is materialized).

    Args:
        dist_or_coords: Coordinates of shape (n, 2) or distance matrix of shape (n, n).
        start: Starting city index in 0..n-1.

    Returns:
        Greedy tour visiting all cities once, beginning at `start`.
    """
    dist_matrix = as_distance_matrix(dist_or_coords)
    n = dist_matrix.shape[0]
    if not (0 <= start < n):
        raise ValueError(f"start city {start} out of range for n={n}.")

    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    current = start

    for _ in range(n - 1):
        # Masked distances are set to +inf; np.argmin selects the smallest index on ties.
        masked_dists = np.where(visited, np.inf, dist_matrix[current])
        next_city = int(np.argmin(masked_dists))
        tour.append(next_city)
        visited[next_city] = True
        current = next_city

    return tour


def two_opt(
    dist_or_coords: np.ndarray,
    tour: Sequence[int] | np.ndarray,
    max_passes: int | None = None,
) -> list[int]:
    """Refine a TSP tour using first-improvement 2-opt edge swaps.

    Repeatedly removes a pair of non-adjacent edges (a, b) and (c, d) and reverses
    the intervening sub-tour whenever (a, c) + (b, d) < (a, b) + (c, d). Assumes a
    symmetric distance metric. Keeps tour[0] fixed at index 0.

    Time complexity: O(n^2) per pass over all O(n^2) non-adjacent edge pairs;
    O(P * n^2) total for P improvement passes (empirically near-quadratic/cubic
    on 2D Euclidean instances, though worst-case exponential on adversarial inputs).
    Space complexity: O(n) for the tour (plus O(n^2) for the distance matrix).

    Args:
        dist_or_coords: Coordinates of shape (n, 2) or symmetric distance matrix (n, n).
        tour: Initial valid tour of length n.
        max_passes: Optional cap on full 2-opt passes; None runs to local optimality.

    Returns:
        2-opt locally optimal tour (or improved tour after `max_passes`), keeping tour[0].
    """
    dist_matrix = as_distance_matrix(dist_or_coords)
    n = dist_matrix.shape[0]
    current_tour = validate_tour(tour, n)
    if n <= 3:
        return current_tour

    tol = 1e-12
    passes = 0
    improved = True

    while improved:
        if max_passes is not None and passes >= max_passes:
            break
        improved = False
        passes += 1

        for i in range(n - 2):
            a = current_tour[i]
            b = current_tour[i + 1]
            d_ab = dist_matrix[a, b]

            for j in range(i + 2, n):
                # Skip adjacent wrap-around pair (0, 1) and (n-1, 0), which reverses the whole cycle.
                if i == 0 and j == n - 1:
                    continue
                c = current_tour[j]
                d = current_tour[(j + 1) % n]

                new_cost = dist_matrix[a, c] + dist_matrix[b, d]
                old_cost = d_ab + dist_matrix[c, d]
                if new_cost < old_cost - tol:
                    current_tour[i + 1 : j + 1] = reversed(current_tour[i + 1 : j + 1])
                    b = current_tour[i + 1]
                    d_ab = dist_matrix[a, b]
                    improved = True

    return current_tour


def solve_nn_two_opt(
    dist_or_coords: np.ndarray,
    start: int = 0,
    max_passes: int | None = None,
) -> list[int]:
    """Solve a TSP instance heuristically with nearest-neighbour followed by 2-opt.

    Time complexity: O(n^2 + P * n^2) = O(P * n^2), where P is the number of 2-opt passes.
    Space complexity: O(n) auxiliary space (O(n^2) for the distance matrix).

    Args:
        dist_or_coords: Coordinates of shape (n, 2) or distance matrix of shape (n, n).
        start: Starting city index in 0..n-1.
        max_passes: Optional cap on 2-opt passes.

    Returns:
        Locally optimal tour starting at `start`.
    """
    dist_matrix = as_distance_matrix(dist_or_coords)
    initial_tour = solve_nearest_neighbour(dist_matrix, start=start)
    return two_opt(dist_matrix, initial_tour, max_passes=max_passes)


def solve_reference_tour(
    dist_or_coords: np.ndarray,
    exact_threshold: int = EXACT_SOLVER_MAX_N,
    start: int = 0,
) -> list[int]:
    """Generate the reference tour: exact Held-Karp for n <= threshold, else NN + 2-opt.

    Time complexity: O(n^2 * 2^(n - 1)) when n <= exact_threshold; O(P * n^2) otherwise.
    Space complexity: O(n * 2^(n - 1)) when n <= exact_threshold; O(n^2) otherwise.

    Args:
        dist_or_coords: Coordinates of shape (n, 2) or distance matrix of shape (n, n).
        exact_threshold: Maximum city count using exact Held-Karp DP (default 12).
        start: Starting city index in 0..n-1.

    Returns:
        Reference tour as a list of city indices starting at `start`.
    """
    dist_matrix = as_distance_matrix(dist_or_coords)
    n = dist_matrix.shape[0]
    if n <= exact_threshold:
        return solve_held_karp(dist_matrix, start=start)
    return solve_nn_two_opt(dist_matrix, start=start)
