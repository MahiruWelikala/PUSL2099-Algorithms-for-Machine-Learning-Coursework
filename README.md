# Intelligent Routing & Decision System

Coursework project for PUSL2099 Algorithms for Machine Learning (C1).

The project will train a NumPy multilayer perceptron (MLP) to select the next city from the eight nearest unvisited candidates. A reference tour solver supplies step-by-step labels. Five optimizers will be compared using the same model initialization and training schedule.

## Planned modules

- `src/data.py`: city instances, reference tours, and per-step feature/label data.
- `src/mlp.py`: NumPy forward pass, softmax cross-entropy, and backpropagation.
- `src/optimizers.py`: SGD, Momentum, Adam, RMSprop, and AdaGrad updates.
- `src/train.py`: reproducible training and benchmark collection.
- `src/plots.py`: combined loss and accuracy plots.
- `src/rollout.py`: convert model choices into a complete tour.
- `src/complexity.py`: documented Big-O analysis helpers/material.

The source modules are currently documented stubs. The core implementation should be developed and understood by the student.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Running

Run commands will be added as the modules are implemented. Put the supplied dataset under `data/` and record its format and provenance here before training.

## Reproducibility

Use the project-wide seed and identical initial weights for each optimizer. Record the exact configuration, dataset, and environment alongside results.

## AI use record

See `AI_LOG.md`. Save the full text of each prompt and assistant response in `ai_logs/prompt_01.md`, `ai_logs/prompt_02.md`, and so on.
