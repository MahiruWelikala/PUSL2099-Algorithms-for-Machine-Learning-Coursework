# Prompt 03b

Date: 12/12/2026
Person: Thevidu Bhanuka
Tool: Codex app
Commit: Prompt 03: NumPy MLP with backprop, tests and math doc (AI-generated with Codex)

CONTEXT FOR THIS SESSION (fresh session, no memory of earlier work)

- Project: PUSL2099 C1 group coursework (Algorithms for Machine Learning). We build a NumPy MLP decision block plus five hand-written optimizers for a TSP-style routing task: at each step the MLP chooses which of the K=8 nearest unvisited cities to visit next. Other members work in parallel on other branches.
- First run git branch --show-current. You must be on branch "feature/mlp". If not, stop and tell me.
- Read README.md, AI_LOG.md, requirements.txt and the files in src/ and tests/, and summarize in a few lines what exists. src/mlp.py should be a documented stub. If it already contains a real implementation, STOP and tell me before changing anything.
- You may ONLY create or edit: src/mlp.py, tests/test_mlp.py, docs/mlp_math.md. Do NOT edit src/data.py, src/optimizers.py, src/train.py, tests/test_project.py, AI_LOG.md, README.md or requirements.txt. If you need a new dependency, tell me the package name and why; do not add it. Only NumPy (and pytest for tests) may be used. No PyTorch/TensorFlow.
- Do not wait for the dataset: all tests use random data. The input feature dimension will be 34 later (4\*K+2 with K=8), but input_dim must be a constructor/layer_sizes argument, never hard-coded.
- Masking of invalid candidates is NOT done inside the MLP: the validity mask is part of the input features, and the rollout code masks logits later. The MLP outputs raw logits.
- GIT RULES: stay on feature/mlp. Do NOT commit and do NOT push. Leave your changes uncommitted so I can review and test them myself. Do not touch main.

SHARED INTERFACE CONTRACT (the optimizers are being written at the same time by someone else; follow this exactly and use exactly these names)

- Shapes: X is (B, n*0); W_l is (n*{l-1}, n_l); b_l is (n_l,); layers are numbered from 1; y is an integer array of shape (B,) with values in [0, K).
- params is a dict[str, np.ndarray] with keys "W1","b1","W2","b2",... in layer order, float64.
- grads has exactly the same keys and shapes as params.
- Optimizers update the arrays in params IN PLACE (e.g. p -= ...), so the code must never depend on params being rebound, and must always read weights from the params dict passed in.
- Public API:
  - class MLP(layer_sizes, activation="relu", l2=0.0) e.g. MLP([34, 64, 64, 8])
  - MLP.init_params(seed) -> params (fresh dict, reproducible from the seed using a local np.random.default_rng, never the global NumPy state)
  - copy_params(params) -> params (module-level function; deep copy, so every optimizer run can start from identical weights)
  - softmax(logits) -> probabilities (module-level function; numerically stable)
  - MLP.forward(X, params) -> (logits, cache) (cache holds the inputs, pre-activations Z_l and activations A_l needed by backward)
  - MLP.loss(logits, y, params) -> float (mean cross-entropy, plus the L2 term if l2 > 0)
  - MLP.backward(cache, y, params) -> grads
  - MLP.loss_and_grads(X, y, params) -> (loss, grads) (one forward pass and one backward pass; the training harness will use this)
  - MLP.predict_proba(X, params), MLP.predict(X, params) (argmax class indices), MLP.accuracy(X, y, params) -> float in [0,1]

SPECIFICATION

1. Configurable layer sizes (at least one hidden layer). Selectable hidden activation: "relu" and "sigmoid", with their derivatives. The output layer is linear (logits) followed by softmax in the loss. He initialization (std = sqrt(2 / fan_in)) for relu, Xavier/Glorot normal (std = sqrt(2 / (fan_in + fan_out))) for sigmoid, biases initialized to zero.
2. Forward propagation caching pre-activations and activations. Softmax subtracts the row maximum for numerical stability.
3. Mean cross-entropy over the batch, computed stably (log-sum-exp / log-softmax, never log(softmax) naively). Optional L2 regularization, default off: loss += 0.5 _ l2 _ sum of squared WEIGHTS (not biases), and the gradient of each W gets + l2 \* W. Document this convention.
4. Backpropagation for every weight and bias, with the derivation written in comments: dL/dZ*out = (softmax - one_hot) / B; dW_l = A*{l-1}^T @ dZ*l; db_l = sum over the batch axis of dZ_l; dA*{l-1} = dZ*l @ W_l^T; dZ*{l-1} = dA*{l-1} \* activation'(Z*{l-1}). Comment every line so a student can explain it.
5. predict, predict_proba and accuracy helpers as listed above.
6. Clear, readable code with docstrings (inputs, outputs, shapes). Add input validation with helpful error messages for: wrong X shape, labels out of range, missing or mismatched params keys/shapes, unknown activation.

TESTS: write tests/test_mlp.py (pytest), using small random float64 data:
a. test_param_keys_and_shapes: keys and shapes follow the contract for a [6, 5, 4, 3] network; grads from backward have identical keys and shapes.
b. test_init_is_seeded_and_copy_is_independent: same seed -> identical params; different seed -> different; copy_params returns arrays that do not share memory with the original; initializing does not change the global NumPy random state.
c. test_he_and_xavier_scale: for a wide layer, the empirical std of W is within 10% of sqrt(2/fan_in) for relu and sqrt(2/(fan_in+fan_out)) for sigmoid; biases are zero.
d. test_softmax_rows_sum_to_one_and_is_stable: rows sum to 1, and very large logits (e.g. 1000) produce no NaN or inf.
e. test_uniform_prediction_loss_is_ln_k: with all-zero logits the loss equals ln(K) (to 1e-9).
f. test_gradient_check_relu, test_gradient_check_sigmoid, test_gradient_check_with_l2: centered finite differences (eps=1e-5) on EVERY parameter entry of a tiny network (e.g. layers [4, 5, 3] and a batch of 6). PRINT the maximum relative error for each case (use pytest -s to see it) and assert it is below 1e-5. If a ReLU check fails because an input sits near a kink at 0, fix it by choosing a different random seed or data, and tell me honestly that you did; do not silently loosen the tolerance.
g. test_inplace_update_changes_output: modify an array in params in place (p -= something), and show that forward gives a different output without re-creating the model.
h. test_l2_changes_loss_and_grad: l2 > 0 increases the loss by exactly 0.5l2sum(W^2) and shifts each W gradient by l2*W; biases are unaffected.
i. test_overfit_20_samples: plain gradient descent written inside the test (params -= lr * grads) reaches at least 95% accuracy on 20 random samples and the loss decreases.
j. test_predict_and_accuracy: predict returns shape (B,) integers in [0,K); accuracy equals the hand-computed fraction on a small example.
k. test_validation_errors: wrong X shape, an out-of-range label, a missing params key and an unknown activation each raise a clear error (ValueError or KeyError).

DOCUMENTATION: write docs/mlp_math.md in clean Markdown with LaTeX math. Start with a "Public API" table listing every public function/class with its signature, inputs, outputs and shapes (teammates writing the optimizers and the training harness will use it without reading the code). Then the full mathematical model: notation, matrix shapes for every layer in the forward and backward pass (use a concrete example network [34, 64, 64, 8] and give every shape), forward equations, activation functions and derivatives, stable softmax and cross-entropy, the L2 term, the backward equations with the full chain-rule derivation, and the initialization formulas with a short justification. This will become Section A of the report.

When finished, RUN: python -m pytest tests/test_mlp.py -v -s and show me the real, complete output, including the printed gradient-check errors. Do not claim a result you did not run.

HOW YOU MUST REPORT BACK, with these 8 headings, none skipped:

1. What you did (step by step, plain language)
2. Files created or changed (path + one-line purpose each)
3. How it works (teach it as if I must defend this in a viva)
4. Why you made these choices (alternatives considered)
5. How to verify it (exact commands and the output I should see)
6. What I should know / be careful about (assumptions, limitations, anything that could cost marks)
7. What to write in the report about this step (2-4 bullet points)
8. Suggested next step
   In heading 6 explain: what gradient checking proves and does not prove, why the initialization scheme matters (He vs Xavier), every matrix shape in the forward and backward pass, and why optimizers need in-place updates. Be honest about anything that failed or that you are unsure about. Never invent results.

## 1. What you did (step by step, plain language)

1. Confirmed the current branch is feature/mlp.
2. Read the README, AI log, requirements, and files in src/ and tests/. The README describes the routing coursework and planned modules; the source files and existing project test are documented stubs. src/mlp.py was a documented stub, so I proceeded.
3. Implemented the NumPy MLP, added focused tests, and wrote the mathematical interface and derivations.
4. Ran the requested pytest command. The first run exposed a gradient dictionary ordering mismatch in the test expectation; I adjusted the returned gradient order to match parameter order and reran the suite successfully.

## 2. Files created or changed (path + one-line purpose each)

- src/mlp.py (/C:/MyworkingFolder/PUSL2099-Algorithms-for-Machine-Learning-Coursework/src/mlp.py) — configurable NumPy classifier, stable loss, backpropagation, and prediction helpers.
- tests/test_mlp.py (/C:/MyworkingFolder/PUSL2099-Algorithms-for-Machine-Learning-Coursework/tests/test_mlp.py) — 13 tests covering the interface, initialization, gradients, validation, and overfitting.
- docs/mlp_math.md (/C:/MyworkingFolder/PUSL2099-Algorithms-for-Machine-Learning-Coursework/docs/mlp_math.md) — public API table, concrete shapes, and forward/backward and initialization derivations.

All changes are uncommitted on feature/mlp. No dependency was added.

## 3. How it works (teach it as if I must defend this in a viva)

For each layer, the MLP multiplies the batch activations by the layer’s weight matrix and adds its bias. Hidden layers apply ReLU or sigmoid; the final layer remains linear and returns raw logits. Softmax subtracts each row’s maximum before exponentiating, and cross-entropy uses log-sum-exp for numerical stability.

Backpropagation starts with (softmax - one*hot) / B, then computes each weight gradient as A*(l-1).T @ dZ*l and each bias gradient as the batch sum of dZ_l. It propagates through each hidden layer using the selected activation derivative. Optional L2 regularization adds 0.5 * l2 _ sum(W\*\_2) to loss and l2 _ W to weight gradients; it does not affect biases.

## 4. Why you made these choices (alternatives considered)

- Used a local default_rng(seed) so initialization is reproducible without changing NumPy’s global random state.
- Used He initialization for ReLU and Xavier/Glorot normal initialization for sigmoid to set scale based on the activation and layer widths.
- Used log-sum-exp for cross-entropy instead of taking the logarithm of softmax probabilities.
- Kept the output as raw logits so rollout can apply candidate masking downstream as specified.

## 5. How to verify it (exact commands and the output I should see)

Run:

python -m pytest tests/test_mlp.py -v -s

Complete output from the successful run:

============================= test session starts =============================
platform win32 -- Python 3.12.0, pytest-9.2.0, pluggy-1.7.0 -- C:\Program Files\Python312\python.exe
cachedir: .pytest_cache
rootdir: C:\MyworkingFolder\PUSL2099-Algorithms-for-Machine-Learning-Coursework
plugins: anyio-4.15.1, langsmith-0.15.1, platformdirs-4.14.0
collecting ... collected 13 items

tests/test_mlp.py::test_param_keys_and_shapes PASSED
tests/test_mlp.py::test_init_is_seeded_and_copy_is_independent PASSED
tests/test_mlp.py::test_he_and_xavier_scale PASSED
tests/test_mlp.py::test_softmax_rows_sum_to_one_and_is_stable PASSED
tests/test_mlp.py::test_uniform_prediction_loss_is_ln_k PASSED
tests/test_mlp.py::test_gradient_check_relu activation='relu', l2=0.0: maximum relative gradient error = 6.651e-09
PASSED
tests/test_mlp.py::test_gradient_check_sigmoid activation='sigmoid', l2=0.0: maximum relative gradient error = 1.283e-08
PASSED
tests/test_mlp.py::test_gradient_check_with_l2 activation='relu', l2=0.07: maximum relative gradient error = 3.614e-09
PASSED
tests/test_mlp.py::test_inplace_update_changes_output PASSED
tests/test_mlp.py::test_l2_changes_loss_and_grad PASSED
tests/test_mlp.py::test_overfit_20_samples PASSED
tests/test_mlp.py::test_predict_and_accuracy PASSED
tests/test_mlp.py::test_validation_errors PASSED

============================== 13 passed in 1.00s ==============================

## 6. What I should know / be careful about (assumptions, limitations, anything that could cost marks)

Gradient checking compares analytic gradients against centered finite differences for every parameter entry in three tiny networks. It supports that the tested derivatives and L2 gradient are implemented consistently for those inputs. It does not prove correctness for every network, input, or numerical condition, nor that training will generalize.

The ReLU checks avoid activations close to zero because ReLU is nondifferentiable at zero. No tolerance was loosened; the selected data and seed produced checks below 1e-5.

He initialization uses standard deviation sqrt(2/fan_in) for ReLU; Xavier uses sqrt(2/(fan_in+fan_out)) for sigmoid. These choices help control activation scales, though initialization alone does not guarantee successful training.

For [34,64,64,8] with batch size B, the forward shapes are: X/A0 (B,34); W1 (34,64), b1 (64,), Z1/A1 (B,64); W2 (64,64), b2 (64,), Z2/A2 (B,64); W3 (64,8), b3 (8,), Z3/logits (B,8). Backward shapes are: dZ3 (B,8), dW3 (64,8), db3 (8,); dZ2 (B,64), dW2 (64,64), db2 (64,); dZ1 (B,64), dW1 (34,64), db1 (64,). The propagated input derivative is (B,34) and is unused for parameter updates.

Optimizers mutate arrays in params in place, so every forward and backward call reads the current arrays from the dictionary. The model does not keep a separate weight copy; rebinding parameters externally would not update the dictionary entries the optimizer and model share.

## 7. What to write in the report about this step (2-4 bullet points)

- Implemented a configurable NumPy MLP that returns raw logits and supports ReLU or sigmoid hidden activations.
- Used stable softmax cross-entropy and optional weight-only L2 regularization.
- Verified gradients against centered finite differences with maximum relative errors below 1.3e-8 in the tested cases.
- Added tests for reproducible initialization, parameter shapes, predictions, validation, and fitting 20 random samples.

## 8. Suggested next step

Review the three uncommitted files, then integrate the optimizer code against the documented parameter and gradient dictionaries.
