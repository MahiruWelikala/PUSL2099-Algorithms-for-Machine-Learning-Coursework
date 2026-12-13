# Prompt 05b

Date: 13/12/2026
Person: Mahiru Welikala
Tool: Codex CLI (model - GPT-6-Luna)
Commit: Prompt 05: training harness, LR sweep and optimizer experiments (AI-generated with Codex CLI, model GPT-6-Luna)

The full run has finished. Do step 5 of the RUN SEQUENCE: read results/, run the sanity checks, and give me the aggregated tables and report headings 5 to 8 with the real numbers.

## 5. How to verify it

I read the 50 per-run JSON files and checked their configurations and epoch histories. The run records contain exactly 25 tuned and 25 same_lr runs: every optimizer has seeds 0–4 in both experiments, with no duplicate optimizer/seed pairs. All recorded runs have 100 epochs, and there are 50 saved model files. summary.csv also has 50 unique rows.

- Tuned divergence: none of the 25 runs diverged.
- Learning-rate edges: none of the selected rates is at a grid edge; no extensions were needed. Selected rates: SGD 0.01, Momentum 0.01, RMSprop 0.0003, AdaGrad 0.03, Adam 0.03.
- Dataset and batches: 6,456 train, 1,298 validation, and 1,488 test examples. At batch size 64, that is 101 batches per epoch, with a final batch of 56.
- Epoch-one loss check: the initial weights and first batch are shared for each matching seed. Replaying the initial first-batch loss gave the same value across optimizers for each seed: 2.2542, 4.0916, 2.3995, 2.7062, and 3.7464 for seeds 0–4. The saved epoch-one train_loss is a running, batch-weighted epoch mean, so it includes updates and is not expected to match across optimizers. In the tuned runs those means ranged from 0.7902 to 1.5523; in same_lr, from 0.8003 to 1.1347.
- Timing: mean epoch times are 28.5–42.6 ms, or about 0.28–0.42 ms per batch. That is plausible for these runs. The run environment records an 8-logical-core Intel CPU. Timings vary by optimizer and seed.
- Baseline discrepancy: the requested 0.7761 baseline does not match this run’s dataset metadata. The actual test baseline—always predicting the most frequent training class, class 0—is 0.7843 (1,167 of 1,488 test labels). All eight classes occur in the test split, so the majority classifier’s balanced accuracy baseline is 1/8 = 0.125, rather than about 0.143.

Aggregates below use the raw run JSONs and sample standard deviation (ddof=1) across five seeds. Training loss is the final epoch’s running loss; epoch-90 is the mean of the per-run first epochs reaching 90% of final validation accuracy.

Tuned

| Optimizer | Selected lr | Test accuracy mean ± std | Final train loss | Epochs to 90% | Mean epoch time (ms) | Test balanced accuracy mean ± std |
| --------- | ----------: | -----------------------: | ---------------: | ------------: | -------------------: | --------------------------------: |
| SGD       |        0.01 |          0.7901 ± 0.0075 |           0.5665 |           1.0 |                 28.5 |                   0.1641 ± 0.0055 |
| Momentum  |        0.01 |          0.7574 ± 0.0165 |           0.1956 |           1.0 |                 29.7 |                   0.2406 ± 0.0236 |
| RMSprop   |      0.0003 |          0.7905 ± 0.0106 |           0.4319 |           1.0 |                 34.0 |                   0.2040 ± 0.0077 |
| AdaGrad   |        0.03 |          0.7793 ± 0.0086 |           0.2674 |           1.0 |                 33.3 |                   0.2362 ± 0.0116 |
| Adam      |        0.03 |          0.7841 ± 0.0121 |           0.5250 |           1.0 |                 42.6 |                   0.1788 ± 0.0219 |

Same learning rate (lr=0.01 for every optimizer)

| Optimizer |   lr | Test accuracy mean ± std | Final train loss | Epochs to 90% | Mean epoch time (ms) | Test balanced accuracy mean ± std |
| --------- | ---: | -----------------------: | ---------------: | ------------: | -------------------: | --------------------------------: |
| SGD       | 0.01 |          0.7901 ± 0.0075 |           0.5665 |           1.0 |                 28.3 |                   0.1641 ± 0.0055 |
| Momentum  | 0.01 |          0.7574 ± 0.0165 |           0.1956 |           1.0 |                 29.7 |                   0.2406 ± 0.0236 |
| RMSprop   | 0.01 |          0.7536 ± 0.0162 |           0.3054 |           1.0 |                 35.4 |                   0.2017 ± 0.0139 |
| AdaGrad   | 0.01 |          0.7937 ± 0.0079 |           0.4701 |           1.0 |                 33.1 |                   0.1909 ± 0.0053 |
| Adam      | 0.01 |          0.7487 ± 0.0107 |           0.1469 |           1.0 |                 38.4 |                   0.2339 ± 0.0174 |

Against the specified 0.7761 threshold, tuned SGD is +0.0140 and RMSprop +0.0144; Momentum is −0.0187, AdaGrad +0.0032, and Adam +0.0080. Those margins should be read against each optimizer’s seed standard deviation in the table. Against the run’s actual 0.7843 majority baseline, SGD and RMSprop are only +0.0058 and +0.0062—each smaller than its across-seed standard deviation. The results do not establish that either beats the actual baseline. All five balanced-accuracy means exceed the 0.125 baseline.

best_config.json selects RMSprop based on mean final validation accuracy. The summary-by-optimizer CSV’s chosen_lr field reports the tuned rate even on same_lr rows; the actual same_lr run JSONs correctly show 0.01. I used the run records for the table above.

## 6. What you should know / be careful about

Timing should be averaged over epochs and seeds, and collected on a quiet machine; background load and hardware affect these small per-epoch measurements. The sweep uses validation metrics only, leaving test accuracy out of learning-rate selection.

Identical initial weights make the initial predictions and loss match on the same first batch. They do not make whole-epoch running losses or training trajectories match, because updates and optimizer state differ. The epoch-one means above reflect that distinction.

This comparison uses one architecture, one data seed, default non-learning-rate optimizer settings, a 30-epoch sweep followed by 100-epoch runs, and one machine. epochs_to_90pct_final_val_acc is 1 for every run; with this relative-to-final threshold, it is not a useful discriminator of later convergence here.

The tuned test-accuracy leaders by mean are RMSprop and SGD, while Momentum and AdaGrad have higher balanced-accuracy means. This differs from a simple expectation that Adam will lead across metrics. A possible explanation—not established by these runs—is that the heavily imbalanced class distribution rewards majority-class accuracy differently from balanced accuracy, and the short sweep may not find each optimizer’s best rate over 100 epochs. The mean differences should not be described as meaningful when they are smaller than seed variation.

## 7. What to write in the report about this step

- The five optimizers were evaluated on the same instance-disjoint dataset with matched initialization seeds and batch orders; the learning-rate sweep selected rates using validation data only.
- On tuned test accuracy, SGD and RMSprop had the highest means, but neither mean exceeded the dataset-derived majority baseline by more than its across-seed standard deviation.
- Momentum and AdaGrad had higher balanced-accuracy means than the other optimizers, showing why accuracy and balanced accuracy tell different stories on this imbalanced test split.
- Report the measured test baseline of 0.7843 and explain that it differs from the anticipated 0.7761; all eight classes were present, making the balanced-accuracy majority baseline 0.125.

## 8. Suggested next step

Use these raw-run aggregates in the methodology and results sections, and verify the same_lr chosen-rate label in summary_by_optimizer.csv before using that file directly.
