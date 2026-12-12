"""Unit tests for src/solvers.py and src/data.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import (
    DEFAULT_GIVEN_DATASET_PATH,
    DEFAULT_K,
    apply_scaler,
    build_dataset,
    build_examples,
    extract_step_features,
    feature_dim,
    feature_names,
    generate_instance,
    load_given_dataset,
    load_scaler,
    normalize_coords,
    reconstruct_coordinates_mds,
    validate_distance_matrix,
)
from src.solvers import (
    solve_brute_force,
    solve_held_karp,
    solve_nearest_neighbour,
    solve_nn_two_opt,
    solve_reference_tour,
    tour_length,
    two_opt,
    validate_tour,
)


class TestSolvers(unittest.TestCase):
    """Tests for tour validation, distance calculation, and reference TSP solvers."""

    def test_validate_tour_accepts_valid_and_rejects_invalid(self) -> None:
        self.assertEqual(validate_tour([0, 2, 1, 3], 4), [0, 2, 1, 3])
        with self.assertRaises(ValueError):
            validate_tour([0, 1, 2], 4)  # wrong length
        with self.assertRaises(ValueError):
            validate_tour([0, 1, 1, 2], 4)  # duplicate city
        with self.assertRaises(ValueError):
            validate_tour([0, 1, 2, 5], 4)  # out-of-range city

    def test_tour_length_matches_between_coords_and_matrix(self) -> None:
        coords = generate_instance(9, seed=7)
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)
        tour = [0, 3, 5, 2, 8, 1, 6, 4, 7]
        self.assertAlmostEqual(
            tour_length(coords, tour),
            tour_length(dist_matrix, tour),
            places=12,
        )

    def test_tour_length_handles_n2_disambiguation(self) -> None:
        coords_2 = np.array([[0.0, 0.0], [3.0, 4.0]])
        dist_2 = np.array([[0.0, 5.0], [5.0, 0.0]])
        self.assertAlmostEqual(tour_length(coords_2, [0, 1]), 10.0, places=12)
        self.assertAlmostEqual(tour_length(dist_2, [0, 1]), 10.0, places=12)

    def test_held_karp_matches_brute_force_for_n7(self) -> None:
        for seed in range(5):
            coords = generate_instance(7, seed=seed)
            hk_tour = solve_held_karp(coords, start=0)
            bf_tour = solve_brute_force(coords, start=0)

            self.assertEqual(len(hk_tour), 7)
            self.assertEqual(set(hk_tour), set(range(7)))
            self.assertEqual(hk_tour[0], 0)

            hk_len = tour_length(coords, hk_tour)
            bf_len = tour_length(coords, bf_tour)
            self.assertAlmostEqual(hk_len, bf_len, places=12)

            # Also verify solving directly from a distance matrix.
            dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
            hk_from_dist = solve_held_karp(dist_matrix, start=0)
            self.assertAlmostEqual(tour_length(dist_matrix, hk_from_dist), bf_len, places=12)

    def test_nn_two_opt_validity_and_non_worsening(self) -> None:
        coords = generate_instance(25, seed=99)
        nn_tour = solve_nearest_neighbour(coords, start=0)
        refined_tour = two_opt(coords, nn_tour)
        ref_tour = solve_reference_tour(coords, start=0)

        for tour in (nn_tour, refined_tour, ref_tour):
            self.assertEqual(len(tour), 25)
            self.assertEqual(set(tour), set(range(25)))
            self.assertEqual(tour[0], 0)

        self.assertLessEqual(tour_length(coords, refined_tour), tour_length(coords, nn_tour) + 1e-12)
        self.assertEqual(refined_tour, solve_nn_two_opt(coords, start=0))


class TestFeaturesAndDataset(unittest.TestCase):
    """Tests for normalization, step features, splits, and leak-free scaling."""

    def test_feature_dimension_and_names(self) -> None:
        self.assertEqual(DEFAULT_K, 8)
        self.assertEqual(feature_dim(8), 34)
        self.assertEqual(len(feature_names(8)), 34)

    def test_build_examples_shape_padding_and_mask(self) -> None:
        # With n=5 and K=8, step 0 has 4 unvisited cities -> 4 real slots, 4 zero-padded slots.
        coords = generate_instance(5, seed=11)
        tour = solve_reference_tour(coords, start=0)
        X, y, skipped = build_examples(coords, tour, K=8)

        self.assertEqual(skipped, 0)
        self.assertEqual(X.shape, (4, 34))
        self.assertEqual(X.dtype, np.float64)
        self.assertEqual(y.shape, (4,))
        self.assertEqual(y.dtype, np.int64)
        self.assertTrue(np.all((y >= 0) & (y < 8)))

        # Step 0 has 4 unvisited cities: masks[0..3] == 1, masks[4..7] == 0, padded coords == 0.
        np.testing.assert_array_equal(X[0, 26:34], np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64))
        np.testing.assert_array_equal(X[0, 12:24], np.zeros(12, dtype=np.float64))
        self.assertAlmostEqual(X[0, 24], 0.0, places=12)  # current == start at step 0
        self.assertAlmostEqual(X[0, 25], 1.0 / 5.0, places=12)  # fraction visited = 1/5

    def test_build_examples_counts_skipped_when_next_not_in_top_k(self) -> None:
        # Put cities 0..10 in a tight cluster near (0, 0) and city 11 far away at (10, 10).
        coords = np.array(
            [[0.01 * i, 0.0] for i in range(11)] + [[10.0, 10.0]],
            dtype=np.float64,
        )
        # Jumping directly from 0 to 11 skips 10 closer unvisited cities -> outside K=8.
        # Returning from 11 -> 10 -> 9 -> ... -> 1 then always picks the nearest city (rank 0).
        tour = [0, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        X, y, skipped = build_examples(coords, tour, K=8)
        self.assertEqual(skipped, 1)
        self.assertEqual(X.shape, (10, 34))
        self.assertEqual(y.shape, (10,))

    def test_extract_step_features_matches_build_examples(self) -> None:
        coords = generate_instance(14, seed=5)
        tour = solve_reference_tour(coords, start=0)
        X, y, skipped = build_examples(coords, tour, K=8)
        self.assertGreater(X.shape[0], 0)
        self.assertEqual(skipped, 0)

        norm_coords = normalize_coords(coords)
        unvisited = set(range(14)) - {tour[0]}
        feat0, cands0 = extract_step_features(norm_coords, tour[0], tour[0], sorted(unvisited), K=8)
        np.testing.assert_allclose(feat0, X[0], atol=1e-12)
        self.assertEqual(cands0[int(y[0])], tour[1])

    def test_normalization_scale_and_translation_invariance(self) -> None:
        coords = generate_instance(15, seed=21)
        tour = solve_reference_tour(coords, start=0)

        X_orig, y_orig, skipped_orig = build_examples(coords, tour, K=8)
        coords_scaled = coords * 100.0 + np.array([250.0, -120.0])
        X_scaled, y_scaled, skipped_scaled = build_examples(coords_scaled, tour, K=8)

        self.assertEqual(skipped_orig, skipped_scaled)
        np.testing.assert_array_equal(y_orig, y_scaled)
        np.testing.assert_allclose(X_orig, X_scaled, atol=1e-12)

    def test_build_dataset_no_instance_leakage_and_mask_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            scaler_file = Path(tmpdir) / "scaler.json"
            dataset = build_dataset(
                num_instances=20,
                n_range=(6, 15),
                seed=123,
                K=8,
                scaler_path=scaler_file,
                verbose=False,
            )

            self.assertTrue(scaler_file.exists())
            reloaded = load_scaler(scaler_file)
            self.assertEqual(reloaded["feature_dim"], 34)

            train_ids = set(dataset["train_instance_ids"].tolist())
            val_ids = set(dataset["val_instance_ids"].tolist())
            test_ids = set(dataset["test_instance_ids"].tolist())

            self.assertTrue(train_ids.isdisjoint(val_ids))
            self.assertTrue(train_ids.isdisjoint(test_ids))
            self.assertTrue(val_ids.isdisjoint(test_ids))
            self.assertEqual(train_ids | val_ids | test_ids, set(range(20)))

            # Check split_instance_sets matches example-level instance IDs.
            self.assertEqual(train_ids, set(dataset["split_instance_sets"]["train"]))
            self.assertEqual(val_ids, set(dataset["split_instance_sets"]["val"]))
            self.assertEqual(test_ids, set(dataset["split_instance_sets"]["test"]))

            # Check mask columns (26..33) remain strictly 0.0 / 1.0 after standardization.
            for split_key in ("X_train", "X_val", "X_test"):
                X_split = dataset[split_key]
                self.assertEqual(X_split.shape[1], 34)
                self.assertEqual(X_split.dtype, np.float64)
                masks = X_split[:, 26:]
                self.assertTrue(np.all(np.isin(masks, [0.0, 1.0])))

            # Training continuous features must have ~0 mean.
            cont_means = dataset["X_train"][:, :26].mean(axis=0)
            np.testing.assert_allclose(cont_means, np.zeros(26), atol=1e-12)


class TestGivenDatasetAndMDS(unittest.TestCase):
    """Tests for loading the supplied 100-city CSV and MDS reconstruction."""

    def test_load_given_dataset_checks_and_mds_quality(self) -> None:
        given = load_given_dataset(DEFAULT_GIVEN_DATASET_PATH, verbose=False)
        dist_matrix, coords, labels = given.dist_matrix, given.coords, given.labels

        self.assertEqual(dist_matrix.shape, (100, 100))
        self.assertEqual(coords.shape, (100, 2))
        self.assertEqual(len(labels), 100)
        self.assertEqual(labels[0], "City_0")
        self.assertEqual(labels[-1], "City_99")

        checks = validate_distance_matrix(dist_matrix, row_labels=labels, col_labels=labels)
        self.assertEqual(checks["nan_count"], 0)
        self.assertTrue(checks["is_symmetric"])
        self.assertTrue(checks["zero_diagonal"])
        self.assertTrue(checks["labels_match"])
        self.assertLess(checks["min_off_diagonal"], 1.0)
        self.assertGreater(checks["max_off_diagonal"], 120.0)

        _, mds_info = reconstruct_coordinates_mds(dist_matrix, n_components=2)
        self.assertGreater(mds_info["variance_explained_positive"], 0.999)
        self.assertLess(mds_info["max_distance_error"], 0.02)
        self.assertLess(mds_info["mean_distance_error_offdiag"], 0.01)

    def test_given_dataset_usable_as_test_only_through_feature_pipeline(self) -> None:
        given = load_given_dataset(DEFAULT_GIVEN_DATASET_PATH, verbose=False)
        tour = solve_reference_tour(given.dist_matrix, start=0)
        X_100, y_100, skipped = build_examples(given.coords, tour, K=8)
        X_100_scaled100, y_100_scaled100, skipped_100 = build_examples(given.coords * 100.0, tour, K=8)

        self.assertEqual(skipped, 0)
        self.assertEqual(skipped_100, 0)
        self.assertEqual(X_100.shape, (99, 34))
        self.assertEqual(y_100.shape, (99,))
        np.testing.assert_allclose(X_100, X_100_scaled100, atol=1e-12)
        np.testing.assert_array_equal(y_100, y_100_scaled100)

        # Ensure scaling via a saved scaler works cleanly on the test-only instance.
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = build_dataset(
                num_instances=10,
                n_range=(8, 15),
                seed=7,
                scaler_path=Path(tmpdir) / "scaler.json",
                verbose=False,
            )
            X_scaled = apply_scaler(X_100, bundle["scaler"])
            self.assertEqual(X_scaled.shape, (99, 34))
            self.assertTrue(np.all(np.isin(X_scaled[:, 26:], [0.0, 1.0])))


if __name__ == "__main__":
    unittest.main()
