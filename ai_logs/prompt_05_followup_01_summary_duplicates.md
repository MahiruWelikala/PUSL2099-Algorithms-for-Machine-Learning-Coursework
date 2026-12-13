# Prompt 05 follow-up 01: duplicate rows in summary.csv

Date: 13-12-2026
Person: Mahiru Welikala
Tool: Codex CLI (model - GPT-6-Luna)
Written after the fact: yes, on 13-12-2026. The exchange happened on the same day.

## Context

After running `python -m src.train --quick` (twice by me, possibly more by the agent), results/quick/summary.csv contained the same 10 lines repeated 5 times. I asked <tool/chat> to help diagnose it (see chat log file <name>).

## Prompt

Bug: re-running `python -m src.train --quick` makes results/quick/summary.csv grow (10 rows after the first run, 20 after the second). Fix src/train.py so that results/summary.csv and results/summary_by_optimizer.csv (and the same files under results/quick/) are REBUILT from the per-run JSON files in the raw/ folder every time they are written, and overwritten, never appended. A run's JSON must be keyed by (experiment, optimizer, lr, seed) so re-running replaces the old file instead of adding another. Add a test that calls the summary writer twice on the same raw folder and asserts that the row count is unchanged and that there are no duplicate (experiment, optimizer, lr, seed) rows. Edit only src/train.py and tests/test_train.py, show me the real pytest output, and do not run the full experiment.

## Full output

Updated src/train.py (/C:/AI Machine Learning/coursework-training/src/train.py) so summary.csv and summary_by_optimizer.csv are rebuilt from raw/\*.json and overwritten. Summary rows are deduplicated by (experiment, optimizer, lr, seed). Run JSON filenames are built from those same fields, so rerunning a matching run replaces its JSON.

Added a regression test in tests/test_train.py (/C:/AI Machine Learning/coursework-training/tests/test_train.py) that rewrites the same run JSON, rebuilds the summaries twice, and checks row counts and duplicate keys. I did not run the full experiment.

Pytest output:

============================= test session starts =============================
platform win32 -- Python 3.12.0, pytest-9.2.0, pluggy-1.7.1
collected 13 items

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
tests/test_train.py::test_summary_csvs_are_rebuilt_without_duplicate_run_rows PASSED

============================== warnings summary ===============================
tests/test_train.py::test_divergence_is_recorded_without_raising
RuntimeWarning: overflow encountered in matmul
RuntimeWarning: invalid value encountered in subtract
RuntimeWarning: overflow encountered in square
RuntimeWarning: invalid value encountered in subtract

======================= 13 passed, 4 warnings in 5.27s ========================

## What I did with it

Ran pytest myself: 13 passed. Re-ran `python -m src.train --quick` twice on a clean results/quick and confirmed summary.csv stayed at 10 rows. Files changed: src/train.py, tests/test_train.py.
