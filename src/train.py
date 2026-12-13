"""Reproducible NumPy MLP training and optimizer comparison harness."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .data import build_dataset
from .mlp import MLP, copy_params
from .optimizers import OPTIMIZER_NAMES, get_optimizer

DEFAULT_HIDDEN = [64, 64]
SWEEP_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
QUICK_GRID = [1e-3, 1e-2, 1e-1]


def load_training_data(data_seed: int = 0, num_instances: int = 400,
                       n_min: int = 8, n_max: int = 40,
                       scaler_path: str | Path = "results/scaler.json",
                       verbose: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build the instance-disjoint synthetic dataset once and report its metadata."""
    bundle = build_dataset(num_instances=num_instances, n_range=(n_min, n_max), seed=data_seed,
                           K=8, scaler_path=scaler_path, verbose=verbose)
    data = {key: np.asarray(bundle[key], dtype=(np.float64 if key.startswith("X_") else np.int64))
            for key in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")}
    stats = bundle["stats"]
    classes, counts = np.unique(data["y_train"], return_counts=True)
    majority = int(classes[np.argmax(counts)])
    test_acc = float(np.mean(data["y_test"] == majority))
    meta = {"input_dim": int(data["X_train"].shape[1]), "K": 8,
            "examples_per_split": {s: int(data[f"X_{s}"].shape[0]) for s in ("train", "val", "test")},
            "class_distribution_per_split": {s: {str(int(c)): int(n) for c, n in zip(*np.unique(data[f"y_{s}"], return_counts=True))}
                                             for s in ("train", "val", "test")},
            "skipped_example_count": int(stats["skipped_count"]),
            "scaler_file": str(scaler_path), "data_seed": int(data_seed),
            "num_instances": int(num_instances), "n_range": [int(n_min), int(n_max)],
            "split_instances": stats["split_instances"],
            "majority_training_class": majority, "majority_class_baseline_test_accuracy": test_acc}
    return data, meta


def make_batch_order(N: int, seed: int, epochs: int) -> list[np.ndarray]:
    """Return each epoch's permutation from a dedicated seed-only RNG."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(N) for _ in range(epochs)]


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(y_true)
    return float(np.mean([np.mean(y_pred[y_true == cls] == cls) for cls in classes])) if classes.size else float("nan")


def evaluate(model: MLP, X: np.ndarray, y: np.ndarray, params: dict[str, np.ndarray]) -> tuple[float, float, float]:
    logits, _ = model.forward(X, params)
    return model.loss(logits, y, params), float(np.mean(np.argmax(logits, axis=1) == y)), balanced_accuracy(y, np.argmax(logits, axis=1))


def train(model_cfg: dict[str, Any], optimizer_name: str, optimizer_cfg: dict[str, Any],
          data: dict[str, np.ndarray], epochs: int, batch_size: int, seed: int,
          record_test: bool = True, _return_params: bool = False) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    hidden = list(model_cfg.get("hidden", DEFAULT_HIDDEN))
    input_dim, K = int(data["X_train"].shape[1]), int(model_cfg.get("K", 8))
    layer_sizes = [input_dim] + hidden + [K]
    model = MLP(layer_sizes, activation="relu", l2=0.0)
    params0 = model.init_params(seed)
    params = copy_params(params0)
    lr = float(optimizer_cfg["lr"])
    other = {k: v for k, v in optimizer_cfg.items() if k != "lr"}
    optimizer = get_optimizer(optimizer_name, params, lr, **other)
    X, y = data["X_train"], data["y_train"]
    orders = make_batch_order(len(y), seed, epochs)
    history: dict[str, Any] = {"config": {"optimizer": optimizer_name, "lr": lr, "seed": int(seed),
        "batch_size": int(batch_size), "epochs": int(epochs), "layer_sizes": layer_sizes,
        "hidden": hidden, "activation": "relu", "l2": 0.0, "hyperparameters": optimizer.hyperparams,
        "data_seed": int(data.get("data_seed", model_cfg.get("data_seed", 0))) if isinstance(data, dict) else 0,
        "diverged": False}, "history": {k: [] for k in ("epoch", "train_loss", "val_loss", "val_acc", "val_bal_acc",
        "epoch_time", "grad_time", "update_time")}, "diverged": False, "diverged_epoch": None}
    if record_test:
        history["history"].update({k: [] for k in ("test_loss", "test_acc", "test_bal_acc")})
    for ep in range(epochs):
        epoch_start = time.perf_counter()
        loss_weighted, seen = 0.0, 0
        grad_total = update_total = 0.0
        for start in range(0, len(y), batch_size):
            idx = orders[ep][start:start + batch_size]
            xb, yb = X[idx], y[idx]
            t0 = time.perf_counter()
            loss, grads = model.loss_and_grads(xb, yb, params)
            grad_total += time.perf_counter() - t0
            if not np.isfinite(loss) or any(not np.all(np.isfinite(g)) for g in grads.values()):
                history["diverged"] = history["config"]["diverged"] = True
                history["diverged_epoch"] = ep + 1
                break
            t0 = time.perf_counter()
            optimizer.step(params, grads)
            update_total += time.perf_counter() - t0
            if any(not np.all(np.isfinite(p)) for p in params.values()):
                history["diverged"] = history["config"]["diverged"] = True
                history["diverged_epoch"] = ep + 1
                break
            loss_weighted += float(loss) * len(yb)
            seen += len(yb)
        epoch_elapsed = time.perf_counter() - epoch_start
        if seen:
            h = history["history"]
            h["epoch"].append(ep + 1)
            h["train_loss"].append(loss_weighted / seen)
            h["epoch_time"].append(epoch_elapsed)
            h["grad_time"].append(grad_total)
            h["update_time"].append(update_total)
            vl, va, vb = evaluate(model, data["X_val"], data["y_val"], params)
            h["val_loss"].append(vl); h["val_acc"].append(va); h["val_bal_acc"].append(vb)
            if record_test:
                tl, ta, tb = evaluate(model, data["X_test"], data["y_test"], params)
                h["test_loss"].append(tl); h["test_acc"].append(ta); h["test_bal_acc"].append(tb)
        if history["diverged"]:
            break
    return (history, params) if _return_params else history


def save_model(path: str | Path, params: dict[str, np.ndarray]) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **params)
    return path


def load_model(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {key: archive[key].copy() for key in archive.files}


def epochs_to_90pct_final_val_acc(curve: list[float]) -> int | None:
    if not curve:
        return None
    threshold = 0.9 * curve[-1]
    return next((i + 1 for i, value in enumerate(curve) if value >= threshold), None)


def select_learning_rates(rows: list[dict[str, Any]], optimizers: list[str] | None = None) -> dict[str, float]:
    chosen = {}
    for opt in (optimizers or OPTIMIZER_NAMES):
        candidates = {}
        for row in rows:
            if row["optimizer"] == opt:
                candidates.setdefault(float(row["lr"]), []).append(row)
        if not candidates:
            continue
        def score(item: tuple[float, list[dict[str, Any]]]) -> tuple[float, float]:
            _, group = item
            if any(bool(r["diverged"]) for r in group):
                return (-float("inf"), -float("inf"))
            return (float(np.mean([r["final_val_acc"] for r in group])), -float(np.mean([r["final_val_loss"] for r in group])))
        chosen[opt] = max(candidates.items(), key=score)[0]
    return chosen


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def _append_csv(path: Path, row: dict[str, Any], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new: writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in columns})


def _summary_row(experiment: str, run: dict[str, Any]) -> dict[str, Any]:
    h, c = run["history"], run["config"]
    last = lambda key: h[key][-1] if h.get(key) else ""
    return {"experiment": experiment, "optimizer": c["optimizer"], "lr": c["lr"], "seed": c["seed"],
        "diverged": run["diverged"], "final_test_acc": last("test_acc"), "final_val_acc": last("val_acc"),
        "final_test_bal_acc": last("test_bal_acc"), "final_val_bal_acc": last("val_bal_acc"),
        "final_train_loss": last("train_loss"), "final_val_loss": last("val_loss"),
        "epochs_to_90pct_final_val_acc": epochs_to_90pct_final_val_acc(h["val_acc"]),
        "mean_epoch_time": float(np.mean(h["epoch_time"])) if h["epoch_time"] else "",
        "median_epoch_time": float(np.median(h["epoch_time"])) if h["epoch_time"] else "",
        "mean_grad_time": float(np.mean(h["grad_time"])) if h["grad_time"] else "",
        "mean_update_time": float(np.mean(h["update_time"])) if h["update_time"] else "",
        "total_train_time": float(np.sum(h["epoch_time"]))}


def _environment(args: argparse.Namespace) -> dict[str, Any]:
    try: commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: commit = None
    return {"date": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
        "cpu_model": platform.processor() or None, "logical_cpu_count": os.cpu_count(),
        "python": sys.version, "numpy": np.__version__, "git_commit": commit, "arguments": vars(args)}


def run_cli(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    if args.quick:
        out = out / "quick"
        args.epochs, args.seeds, args.sweep_epochs, args.sweep_seeds = 5, 1, 2, 1
        args.num_instances = args.num_instances or 20
        args.n_min, args.n_max = 8, 12
    out.mkdir(parents=True, exist_ok=True)
    log_dir = out / "logs"; log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{args.stage}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    def log(message: str) -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as f: f.write(message + "\n")
    data, meta = load_training_data(args.data_seed, args.num_instances or 400, args.n_min, args.n_max,
                                    out / "scaler.json", verbose=False)
    data["data_seed"] = args.data_seed
    _write_json(out / "dataset_info.json", meta)
    model_cfg = {"hidden": args.hidden, "K": 8, "data_seed": args.data_seed}
    # One untimed warm-up run, discarded.
    train(model_cfg, "sgd", {"lr": 0.01}, data, 1, args.batch_size, 9999, record_test=False)
    sweep_rows: list[dict[str, Any]] = []
    best: dict[str, float] = {}
    grid = QUICK_GRID.copy() if args.quick else SWEEP_GRID.copy()
    if args.stage in ("sweep", "all"):
        for extension in range(3):
            sweep_rows.clear()
            total = len(OPTIMIZER_NAMES) * len(grid) * args.sweep_seeds; done = 0
            sweep_clock = time.perf_counter()
            for opt in OPTIMIZER_NAMES:
                for lr in grid:
                    for seed in range(100, 100 + args.sweep_seeds):
                        run = train(model_cfg, opt, {"lr": lr}, data, args.sweep_epochs, args.batch_size, seed, False)
                        h = run["history"]
                        row = {"optimizer": opt, "lr": lr, "seed": seed,
                               "final_val_acc": h["val_acc"][-1] if h["val_acc"] else 0.0,
                               "final_val_loss": h["val_loss"][-1] if h["val_loss"] else float("inf"), "diverged": run["diverged"]}
                        sweep_rows.append(row); _append_csv(out / "lr_sweep.csv", row, list(row))
                        done += 1
                        elapsed = time.perf_counter() - sweep_clock
                        eta = elapsed / done * (total - done)
                        log(f"[{done}/{total}] {opt}, lr={lr:g}, seed={seed}, final val accuracy={row['final_val_acc']:.4f}, elapsed={elapsed:.1f}s, ETA={eta:.1f}s")
            best = select_learning_rates(sweep_rows)
            if args.quick or extension == 2 or not any((best[o] == grid[0] or best[o] == grid[-1]) for o in best): break
            if any(best[o] == grid[0] for o in best): grid.insert(0, grid[0] / 3.0)
            if any(best[o] == grid[-1] for o in best): grid.append(grid[-1] * 3.0)
        _write_json(out / "best_lr.json", {"learning_rates": best, "grid": grid, "edge_extensions": extension})
    if args.stage in ("main", "same-lr", "all"):
        if not best and (out / "best_lr.json").exists(): best = json.loads((out / "best_lr.json").read_text(encoding="utf-8"))["learning_rates"]
        if not best: best = {o: 0.01 for o in OPTIMIZER_NAMES}
        # Same-lr deliberately measures the cost of NOT tuning each optimizer.
        stages = ["tuned", "same_lr"] if args.stage == "all" else ["same_lr" if args.stage == "same-lr" else "tuned"]
        summary_columns = ["experiment", "optimizer", "lr", "seed", "diverged", "final_test_acc", "final_val_acc", "final_test_bal_acc", "final_val_bal_acc", "final_train_loss", "final_val_loss", "epochs_to_90pct_final_val_acc", "mean_epoch_time", "median_epoch_time", "mean_grad_time", "mean_update_time", "total_train_time"]
        for experiment in stages:
            rows = []
            total, done = 5 * args.seeds, 0
            for seed in range(args.seeds):
                rotation = seed % 5
                for j in range(5):
                    opt = OPTIMIZER_NAMES[(rotation + j) % 5]
                    lr = best[opt] if experiment == "tuned" else 0.01
                    fname = f"{experiment}_{opt}_lr{lr:g}_seed{seed}.json"
                    raw_path = out / "raw" / fname
                    model_path = out / "models" / f"{experiment}_{opt}_seed{seed}.npz"
                    expected = {"optimizer": opt, "lr": lr, "seed": seed, "epochs": args.epochs,
                                "batch_size": args.batch_size, "hidden": list(args.hidden), "data_seed": args.data_seed}
                    reusable = False
                    if args.skip_existing and raw_path.exists() and model_path.exists():
                        candidate = json.loads(raw_path.read_text(encoding="utf-8"))
                        cfg = candidate.get("config", {})
                        reusable = all(cfg.get(key) == value for key, value in expected.items())
                    if reusable:
                        run, final_params = candidate, load_model(model_path)
                    else:
                        run, final_params = train(model_cfg, opt, {"lr": lr}, data, args.epochs, args.batch_size, seed, True, _return_params=True)
                        run["config"]["experiment"] = experiment
                        _write_json(raw_path, run)
                        save_model(model_path, final_params)
                    row = _summary_row(experiment, run); rows.append(row)
                    _rebuild_summaries_from_raw(out, best)
                    done += 1
                    elapsed = sum(float(r["mean_epoch_time"] or 0) for r in rows)
                    remaining = elapsed / done * (total - done) if done else 0
                    log(f"[{done}/{total}] {opt}, lr={lr:g}, seed={seed}, final val accuracy={row['final_val_acc']}, elapsed={elapsed:.1f}s, ETA={remaining:.1f}s")
            _rebuild_summaries_from_raw(out, best)
            if experiment == "tuned":
                by_opt = {o: [r for r in rows if r["optimizer"] == o] for o in OPTIMIZER_NAMES}
                winner = max(OPTIMIZER_NAMES, key=lambda o: np.mean([r["final_val_acc"] for r in by_opt[o]]))
                _write_json(out / "best_config.json", {"optimizer": winner, "lr": best[winner], "model_config": model_cfg,
                    "model_files": [f"{winner}_seed{s}.npz" for s in range(args.seeds)]})
    _write_json(out / "run_environment.json", _environment(args))
    log(f"Wrote run outputs under {out}")


def _rebuild_summaries_from_raw(out: Path, best: dict[str, float] | None = None) -> None:
    """Overwrite both summary CSVs from the current per-run JSON records.

    The logical run key is (experiment, optimizer, learning rate, seed). If raw
    contains multiple files for a key, the lexically last filename supplies the
    single summary row; normal run writes use a filename derived from that key.
    """
    best = best or {}
    columns = ["experiment", "optimizer", "lr", "seed", "diverged", "final_test_acc", "final_val_acc",
        "final_test_bal_acc", "final_val_bal_acc", "final_train_loss", "final_val_loss",
        "epochs_to_90pct_final_val_acc", "mean_epoch_time", "median_epoch_time", "mean_grad_time",
        "mean_update_time", "total_train_time"]
    by_key: dict[tuple[str, str, float, int], dict[str, Any]] = {}
    raw_dir = out / "raw"
    if raw_dir.exists():
        for path in sorted(raw_dir.glob("*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            cfg = run.get("config", {})
            experiment = cfg.get("experiment")
            if experiment is None:
                continue
            key = (str(experiment), str(cfg["optimizer"]), float(cfg["lr"]), int(cfg["seed"]))
            by_key[key] = _summary_row(str(experiment), run)
    rows = [by_key[k] for k in sorted(by_key)]

    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    numeric = ["lr", "final_test_acc", "final_val_acc", "final_test_bal_acc", "final_val_bal_acc",
        "final_train_loss", "final_val_loss", "epochs_to_90pct_final_val_acc", "mean_epoch_time",
        "median_epoch_time", "mean_grad_time", "mean_update_time", "total_train_time"]
    summary_columns = ["experiment", "optimizer", "chosen_lr"] + [
        field for name in numeric for field in (f"{name}_mean", f"{name}_std")]
    with (out / "summary_by_optimizer.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_columns)
        writer.writeheader()
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault((row["experiment"], row["optimizer"]), []).append(row)
        for experiment, optimizer in sorted(groups):
            group = groups[(experiment, optimizer)]
            chosen_lr = best.get(optimizer, group[0]["lr"])
            record: dict[str, Any] = {"experiment": experiment, "optimizer": optimizer, "chosen_lr": chosen_lr}
            for name in numeric:
                vals = [float(r[name]) for r in group if r.get(name) not in ("", None)]
                record[f"{name}_mean"] = float(np.mean(vals)) if vals else ""
                record[f"{name}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else ""
            writer.writerow(record)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["sweep", "main", "same-lr", "all"], default="all")
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seeds", type=int, default=5); p.add_argument("--sweep-epochs", type=int, default=30)
    p.add_argument("--sweep-seeds", type=int, default=2); p.add_argument("--hidden", type=int, nargs="+", default=DEFAULT_HIDDEN)
    p.add_argument("--data-seed", type=int, default=0); p.add_argument("--num-instances", type=int)
    p.add_argument("--n-min", type=int, default=8); p.add_argument("--n-max", type=int, default=40)
    p.add_argument("--out-dir", default="results"); p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--quick", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    run_cli(args)


if __name__ == "__main__":
    main()
