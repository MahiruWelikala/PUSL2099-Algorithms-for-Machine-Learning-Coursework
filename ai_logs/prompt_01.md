You are my pair-programming mentor and engineer for a university coursework: PUSL2099 Algorithms for Machine Learning (C1). Work inside the current folder.

## The assignment (summary)

- Build an Intelligent Routing & Decision System. An MLP "decision block" decides which city to visit next, so that a tour visits all cities and returns to the start (TSP-style).
- Task 1: MLP classifier written from scratch in NumPy: input layer matching feature dimension, at least one hidden layer with non-linear activation (ReLU), output layer producing route decisions. Implement forward propagation, loss, and backpropagation.
- Task 2: Implement FIVE optimizers myself: SGD, SGD with Momentum, Adam, RMSprop, AdaGrad. Train under identical epochs, batch size, and initial weights.
- Task 3: Collect final test accuracy, training loss per epoch, training time per epoch. Plot Loss vs Epochs, Accuracy vs Epochs for all optimizers on combined charts.
- Deliverables: source code (modular), report sections on MLP formulation, optimizer evaluation, and Big-O complexity analysis of forward pass, backprop, and per-parameter updates for each optimizer. The report also needs problem formulation (input, output, constraints) and algorithm justification, plus appendices: inline source code, screenshots (tour output for n=100, runtime console output), and an AI tool use log (every prompt and full output).
- Marking: 50% MLP and optimizer implementation (modular code, all 5 optimizers, clear plots, comprehensive benchmarking), 50% analysis (connect update-rule theory to empirical curves, critical evaluation of trade-offs). Higher accuracy does NOT give higher marks; documented logic does.
- Plagiarism rule: the core implementation must be demonstrably my own work, so write clear code I can understand and explain line by line.

## Design decisions (follow these)

- Python 3.10+, NumPy only for the MLP/optimizers (no PyTorch/TensorFlow in the main code). matplotlib, pandas, scipy allowed. PyTorch may be used ONLY in an optional test file to cross-check my optimizers, and must not be required to run the project.
- Data: one given dataset instance (I will put it in data/) plus synthetic random-city instances.
- Labels: a reference solver (exact DP for small n, nearest-neighbour + 2-opt for larger n) produces a good tour. Each step of the tour becomes one training example.
- Features per step: relative (dx, dy) and distance to the K nearest unvisited cities (K=8, sorted by distance), distance from current city back to the start, and fraction of cities visited. Label = index (0..K-1) of the candidate that the reference tour visits next. This makes the model size independent of n.
- Output layer: K logits with softmax, cross-entropy loss.
- Reproducibility: a global seed, identical initial weights for all optimizers.

## Repo structure to create

README.md, requirements.txt, data/, src/ (data.py, mlp.py, optimizers.py, train.py, plots.py, rollout.py, complexity.py), tests/, results/ (figures, tables, logs), report/, AI_LOG.md

## Your tasks now

1. Create the folder structure, requirements.txt, a .gitignore, an empty-but-documented stub for each file (docstring describing its purpose), and initialize git with a first commit.
2. Create AI_LOG.md with a template table (Date | Prompt number | Prompt summary | Full output location | What was used in the code). Add an entry for this prompt. Also create a folder ai_logs/ and tell me to save each full prompt/response there as prompt_01.md, prompt_02.md, etc.
3. Print my Python version, OS, CPU model, core count and RAM (write this to results/environment.txt too), because the report needs hardware details.

## HOW YOU MUST REPORT BACK (applies to every prompt in this project)

After finishing, give a detailed report with these headings:

1. What you did (step by step, plain language)
2. Files created or changed (path + one-line purpose each)
3. How it works (explain the key concepts and logic as if teaching a student who must defend this in a viva)
4. Why you made these choices (alternatives considered)
5. How to verify it (exact commands to run and what output I should see)
6. What I should know / be careful about (assumptions, limitations, anything that could cost marks)
7. What to write in the report about this step (2-4 bullet points I can use)
8. Suggested next step
   Do not skip a heading. Be honest about anything that failed or that you are unsure about. Never invent results; only report what you actually ran.

## 1. What you did (step by step, plain language)

- Created the requested project folders and documented Python stubs.
- Added setup instructions, dependencies, a .gitignore, the AI-use log template, and the environment record.
- Recorded the available system details: Python 3.12.0, Windows 11, 8 logical processors, and 23.68 GiB RAM. The CPU identifier is available, but its marketing model was not.
- Initialized Git. The first commit could not be created: the workspace permits reading .git but not writing to it, so Git could not create its index.

## 2. Files created or changed (path + one-line purpose each)

- README.md (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/README.md) — project overview, planned modules, setup, and reproducibility notes.
- requirements.txt (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/requirements.txt) — lists NumPy, matplotlib, pandas, and SciPy.
- .gitignore (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/.gitignore) — excludes common Python/editor files and generated result files.
- AI_LOG.md (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/AI_LOG.md) — transcript index template with an entry for this prompt.
- results/environment.txt (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/results/environment.txt) — recorded Python, OS, CPU identifier, logical cores, and RAM.
- src/data.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/src/data.py), src/mlp.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/src/mlp.py), src/optimizers.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/src/optimizers.py), src/train.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/src/train.py), src/plots.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/src/plots.py), src/rollout.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/src/rollout.py), src/complexity.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/src/complexity.py) — documented stubs for the planned modules.
- tests/test_project.py (/C:/Users/Mahiru/OneDrive/Desktop/Algo Machine learning/tests/test_project.py) — documented placeholder for student-authored checks.
- Created ai_logs/, report/, and results/figures/, results/tables/, results/logs/, with .gitkeep files so the empty folders are retained.
- Left the existing dataset at data/tsp_data_100_distance_matrix.csv untouched.

## 3. How it works (explain the key concepts and logic as if teaching a student who must defend this in a viva)

The project structure separates data preparation, the MLP, optimizer rules, training, plotting, tour rollout, and complexity analysis. That separation should make it easier to explain and inspect each part independently.

The source files contain only purpose docstrings at this stage. There is no MLP, optimizer, reference solver, or training behavior implemented yet. The README records the planned fixed-size candidate input and five-optimizer comparison.

## 4. Why you made these choices (alternatives considered)

I kept the requested modules as stubs instead of generating working algorithm code, so you can build and defend the core implementation yourself. I used the standard Python dependency list and kept PyTorch out of the required dependencies.

The hardware-management query was denied, so I used the available Windows environment identifier for the CPU and Windows’ memory status API for RAM. I recorded the CPU string as an identifier rather than claiming it is a precise commercial model.

## 5. How to verify it (exact commands to run and what output I should see)

From the project folder, run:

python --version
Get-Content results/environment.txt
Get-ChildItem -Recurse -File
git status --short --branch

You should see Python 3.12.0, the recorded environment details, and the project files. Git should report an initialized master branch with untracked files and no commits yet.

Git initialization succeeded, but the commit did not. Git reported Permission denied while trying to create .git/index.lock. I could not complete the requested first commit within the current filesystem permissions.

## 6. What I should know / be careful about (assumptions, limitations, anything that could cost marks)

- Save the full text of this prompt and the complete assistant response in ai_logs/prompt_01.md. For later exchanges, use prompt_02.md, prompt_03.md, and so on; the AI log currently points to these files but does not contain the full transcript.
- Git is initialized, but no files have been committed. The current environment cannot write Git’s index under .git.
- The CPU detail is a Windows processor identifier, not a verified CPU model name.
- The supplied dataset file already exists. Its schema and provenance are not documented yet.

## 7. What to write in the report about this step (2-4 bullet points I can use)

- The repository was organized into separate modules for data, model, optimizers, training, plotting, rollout, and complexity analysis.
- Environment details were recorded for reproducibility: Python 3.12.0, Windows 11, 8 logical processors, and 23.68 GiB RAM.
- The project currently contains documented stubs; no algorithm implementation or benchmark results have been produced yet.

## 8. Suggested next step

Build src/data.py first: inspect the provided CSV format, document it, and implement feature and label generation for the reference tour. You can also retry the initial Git commit in an environment where .git is writable.
