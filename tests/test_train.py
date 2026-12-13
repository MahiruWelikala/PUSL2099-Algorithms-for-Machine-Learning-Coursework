import numpy as np
import csv

from src import train as tr
from src.mlp import MLP, copy_params
from src.optimizers import OPTIMIZER_NAMES, get_optimizer


def tiny_data(seed=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(64, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    return {"X_train": X, "y_train": y, "X_val": X.copy(), "y_val": y.copy(),
            "X_test": X.copy(), "y_test": y.copy(), "data_seed": 0}


def test_initial_parameters_same_across_optimizers_and_different_across_seeds():
    m = MLP([4, 5, 2])
    initial = [m.init_params(23) for _ in OPTIMIZER_NAMES]
    assert all(all(np.array_equal(initial[0][k], p[k]) for k in p) for p in initial[1:])
    later = m.init_params(24)
    assert any(not np.array_equal(initial[0][k], later[k]) for k in later)


def test_batch_orders_share_seed_and_change_with_seed():
    a, b, c = tr.make_batch_order(37, 8, 3), tr.make_batch_order(37, 8, 3), tr.make_batch_order(37, 9, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert any(not np.array_equal(x, y) for x, y in zip(a, c))


def test_repeat_runs_have_same_metrics():
    d = tiny_data()
    a = tr.train({"hidden": [6], "K": 2}, "adam", {"lr": .01}, d, 4, 16, 2)
    b = tr.train({"hidden": [6], "K": 2}, "adam", {"lr": .01}, d, 4, 16, 2)
    for key in a["history"]:
        if "time" not in key:
            assert a["history"][key] == b["history"][key]


def test_each_optimizer_lowers_loss_on_learnable_problem():
    d = tiny_data()
    for opt in OPTIMIZER_NAMES:
        run = tr.train({"hidden": [8], "K": 2}, opt, {"lr": .01}, d, 15, 16, 3)
        assert run["history"]["train_loss"][-1] < run["history"]["train_loss"][0]


def test_divergence_is_recorded_without_raising():
    d = tiny_data()
    run = tr.train({"hidden": [4], "K": 2}, "sgd", {"lr": 1e308}, d, 3, 8, 1)
    assert run["diverged"]
    assert run["diverged_epoch"] is not None


def test_epoch_timing_excludes_evaluation(monkeypatch):
    d = tiny_data()
    original = tr.evaluate
    def slow(*args):
        import time
        time.sleep(.08)
        return original(*args)
    monkeypatch.setattr(tr, "evaluate", slow)
    run = tr.train({"hidden": [4], "K": 2}, "sgd", {"lr": .01}, d, 1, 64, 1)
    assert run["history"]["epoch_time"][0] < .08


def test_epochs_to_ninety_percent_curve():
    curve = [.1, .5, .8, .9, .9]
    assert tr.epochs_to_90pct_final_val_acc(curve) == 4  # 0.9 * final 0.9 = 0.81; epoch 4 is first >= 0.81


def test_lr_selection_uses_validation_not_test():
    rows = [{"optimizer": "adam", "lr": .001, "seed": s, "final_val_acc": .8, "final_val_loss": .5,
             "final_test_acc": .2 if s == 0 else .3, "diverged": False} for s in (100, 101)]
    rows += [{"optimizer": "adam", "lr": .01, "seed": s, "final_val_acc": .7, "final_val_loss": .6,
              "final_test_acc": .99, "diverged": False} for s in (100, 101)]
    assert tr.select_learning_rates(rows, ["adam"]) == {"adam": .001}


def test_saved_model_has_identical_predictions(tmp_path):
    d = tiny_data()
    run, params = tr.train({"hidden": [5], "K": 2}, "adam", {"lr": .01}, d, 2, 16, 2, _return_params=True)
    path = tr.save_model(tmp_path / "m.npz", params)
    loaded = tr.load_model(path)
    m = MLP(run["config"]["layer_sizes"])
    assert np.array_equal(m.predict(d["X_test"], params), m.predict(d["X_test"], loaded))


def test_no_test_evaluation_in_sweep_mode(monkeypatch):
    d = tiny_data()
    def fail_on_test(model, X, y, params):
        if X is d["X_test"]:
            raise AssertionError("test evaluation called")
        return 0.1, .5, .5
    monkeypatch.setattr(tr, "evaluate", fail_on_test)
    run = tr.train({"hidden": [3], "K": 2}, "sgd", {"lr": .01}, d, 1, 8, 1, record_test=False)
    assert "test_acc" not in run["history"]


def test_quick_outputs_stay_in_quick_directory(tmp_path, monkeypatch):
    args = tr.build_parser().parse_args(["--quick", "--stage", "sweep", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(tr, "SWEEP_GRID", [.001])
    tr.run_cli(args)
    assert (tmp_path / "quick" / "dataset_info.json").exists()
    assert not (tmp_path / "dataset_info.json").exists()


def test_balanced_accuracy_ignores_absent_classes():
    labels, pred = np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0])
    assert np.mean(labels == pred) == .75  # 3/4 correct
    assert tr.balanced_accuracy(labels, pred) == .5  # (recall 1.0 for class 0 + 0.0 for class 1)/2


def test_summary_csvs_are_rebuilt_without_duplicate_run_rows(tmp_path):
    out = tmp_path / "results"
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True)
    run = {
        "config": {"experiment": "tuned", "optimizer": "adam", "lr": 0.001, "seed": 0},
        "diverged": False,
        "history": {
            "epoch": [1], "train_loss": [0.8], "val_loss": [0.7], "val_acc": [0.6],
            "val_bal_acc": [0.5], "test_loss": [0.75], "test_acc": [0.55],
            "test_bal_acc": [0.45], "epoch_time": [0.1], "grad_time": [0.07],
            "update_time": [0.02],
        },
    }
    raw_path = raw_dir / "tuned_adam_lr0.001_seed0.json"
    tr._write_json(raw_path, run)

    tr._rebuild_summaries_from_raw(out, {"adam": 0.001})
    first_summary = (out / "summary.csv").read_text(encoding="utf-8")
    first_optimizer_summary = (out / "summary_by_optimizer.csv").read_text(encoding="utf-8")
    with (out / "summary.csv").open(newline="", encoding="utf-8") as f:
        first_row_count = len(list(csv.DictReader(f)))
    with (out / "summary_by_optimizer.csv").open(newline="", encoding="utf-8") as f:
        first_optimizer_row_count = len(list(csv.DictReader(f)))

    # Rewriting the same logical run updates its keyed JSON instead of creating
    # another record, and rebuilding summaries remains idempotent.
    run["history"]["val_acc"] = [0.65]
    tr._write_json(raw_path, run)
    tr._rebuild_summaries_from_raw(out, {"adam": 0.001})

    with (out / "summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["experiment"], r["optimizer"], float(r["lr"]), int(r["seed"])) for r in rows]
    assert len(rows) == 1
    assert len(keys) == len(set(keys))
    assert rows[0]["final_val_acc"] == "0.65"
    assert len(list(raw_dir.glob("*.json"))) == 1

    with (out / "summary_by_optimizer.csv").open(newline="", encoding="utf-8") as f:
        optimizer_rows = list(csv.DictReader(f))
    assert len(optimizer_rows) == 1
    assert len(rows) == first_row_count
    assert len(optimizer_rows) == first_optimizer_row_count

