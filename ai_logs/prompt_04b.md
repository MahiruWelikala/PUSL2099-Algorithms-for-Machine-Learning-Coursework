# Prompt 04b

Date: 12/12/2026
Person: Dhananjaya Thennakoon
Tool: Claude
Commit: <test, md, scripts, tests, Optimizers , prompt_04a >   

SANDBOX MODE (this overrides parts of the prompt below)
You are running in a sandbox that does NOT contain our Git repository. Ignore every instruction below that involves Git: the `git branch --show-current` check, reading README.md/AI_LOG.md/requirements.txt, summarizing existing files, and the GIT RULES. Do not clone or fetch anything, do not run git commands, and do not commit or push. Instead:
- Create ONLY these files in your working directory, using exactly these relative paths: src/optimizers.py, tests/test_optimizers.py, scripts/plot_optimizer_paths.py, results/figures/optimizer_paths.png, docs/optimizers_math.md. Add an empty src/__init__.py ONLY inside the sandbox if you need it to run the tests, and tell me you did; I will not copy it back.
- Install nothing except what is needed to run the tests (numpy, pytest, matplotlib). If torch is not installed, the optional torch test must skip.
- Run `python -m pytest tests/test_optimizers.py -v -s` and the plotting script, and show me the real output.
- Give me each of the five files as a download or as a complete, untruncated code block so I can copy it into my own repository. Tell me the exact path for each file.
- In your report, state clearly that the code was run in a sandbox and that I must re-run the tests on my own machine before committing.
Everything else in the prompt below stays the same, including the shared interface contract, the public API, the tests and the 8 report headings.


CONTEXT FOR THIS SESSION (fresh session, no memory of earlier work)
- Project: PUSL2099 C1 group coursework (Algorithms for Machine Learning). We build a NumPy MLP decision block plus FIVE hand-written optimizers for a TSP-style routing task. Another member is writing the MLP (src/mlp.py) on a different branch at the same time. The training harness will later compare the five optimizers under identical epochs, batch sizes and initial weights.
- First run `git branch --show-current`. You must be on branch "feature/optimizers". If not, stop and tell me.
- Read README.md, AI_LOG.md, requirements.txt and the files in src/ and tests/, and summarize in a few lines what exists. src/optimizers.py should be a documented stub. If it already contains a real implementation, STOP and tell me before changing anything.
- You may ONLY create or edit: src/optimizers.py, tests/test_optimizers.py, scripts/plot_optimizer_paths.py (create the scripts/ folder), results/figures/optimizer_paths.png, docs/optimizers_math.md. Do NOT edit src/mlp.py, src/data.py, src/train.py, tests/test_project.py, AI_LOG.md, README.md or requirements.txt. Do not import src/mlp.py; the MLP does not exist on this branch. Only NumPy may be used in src/optimizers.py. matplotlib is allowed in the plotting script. PyTorch may be used ONLY inside one optional test that is skipped when torch is not installed; it must never be imported by src/ code, and you must not add it to requirements. If you need any other new dependency, tell me the package name and why; do not add it.
- GIT RULES: stay on feature/optimizers. Do NOT commit and do NOT push. Leave your changes uncommitted so I can review and test them myself. Do not touch main.

SHARED INTERFACE CONTRACT (the MLP and the training harness are written by other people; follow this exactly and use exactly these names)
- params is a dict[str, np.ndarray] with keys such as "W1","b1","W2","b2",... Arrays are float64 and can have any shape (2D weights, 1D biases). grads is a dict with exactly the same keys and shapes as params.
- Optimizer.step(params, grads) updates the arrays inside params IN PLACE (e.g. p -= ...). Never rebind dict entries, never return new arrays instead of updating, and never modify grads.
- State buffers (velocity, squared-gradient averages, Adam moments) are created in __init__ with the same keys and shapes as params, initialized to zero.
- The same interface must work for 2D test functions: params = {"x": np.array([x0, y0])}, grads = {"x": gradient}.

PUBLIC API (exact names)
- class Optimizer (base class): __init__(self, params, lr, **hyperparams); step(self, params, grads) -> None; reset(self) -> None (zeros all state buffers and the step counter so the optimizer behaves as freshly created). Class attribute NUM_STATE_BUFFERS (extra buffers of size P, where P is the number of parameters). Validate in __init__ and step with clear error messages: lr must be > 0; hyperparameters in valid ranges (betas and rho in [0, 1), eps > 0); in step, grads keys and shapes must match the params keys and shapes that the optimizer was created with, else raise ValueError.
- class SGD(params, lr=0.01). NUM_STATE_BUFFERS = 0.   theta <- theta - lr * g
- class SGDMomentum(params, lr=0.01, beta=0.9). NUM_STATE_BUFFERS = 1. Classical momentum, the same convention as PyTorch with dampening 0:   v <- beta * v + g ;  theta <- theta - lr * v   (v starts at zero).
- class RMSprop(params, lr=0.001, rho=0.9, eps=1e-8). NUM_STATE_BUFFERS = 1.   s <- rho * s + (1 - rho) * g^2 ;  theta <- theta - lr * g / (sqrt(s) + eps)
- class AdaGrad(params, lr=0.01, eps=1e-10). NUM_STATE_BUFFERS = 1.   G <- G + g^2 ;  theta <- theta - lr * g / (sqrt(G) + eps)
- class Adam(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8). NUM_STATE_BUFFERS = 2, plus a scalar step counter t.   t <- t + 1 ;  m <- beta1*m + (1 - beta1)*g ;  v <- beta2*v + (1 - beta2)*g^2 ;  m_hat = m / (1 - beta1^t) ;  v_hat = v / (1 - beta2^t) ;  theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
- OPTIMIZER_NAMES = ["sgd", "momentum", "rmsprop", "adagrad", "adam"] and get_optimizer(name, params, lr, **hyperparams) -> Optimizer (a simple lookup; unknown names raise a clear ValueError). The training harness will use these.

CODE QUALITY
- Each class has a docstring with: the exact update equations, the number of extra state buffers, the default hyperparameters, and a one-line intuition. Comment every line of every update rule so a student can explain it in a viva. Write simple, readable code (loop over the dict keys; no clever tricks).
- Do not copy code from PyTorch or any library. Write the update rules yourself from the equations above.

TESTS: write tests/test_optimizers.py (pytest), NumPy only except for the one optional torch test.
 a. test_hand_computed_single_steps: for theta = 1.0, g = 0.5, lr = 0.1 (params = {"x": np.array([1.0])}, grads = {"x": np.array([0.5])}), with each test showing the arithmetic in comments, the expected result after ONE step is: SGD 0.95; SGDMomentum (beta 0.9) 0.95; RMSprop (rho 0.9, eps 1e-8) 0.683772 (s = 0.025, sqrt(s) = 0.158114, step = 0.316228); AdaGrad 0.9 (G = 0.25, sqrt = 0.5); Adam 0.9 (m = 0.05, v = 0.00025, m_hat = 0.5, v_hat = 0.25). After a SECOND step with the same gradient, SGDMomentum gives 0.855 (v = 0.95). Check these numbers by hand yourself before asserting them (tolerance 1e-6) and tell me if any of my numbers is wrong.
 b. test_quadratic_decreases: every optimizer, on the elongated quadratic f(x, y) = 0.5 * (x^2 + 25 * y^2) from the start (4, 2), with a sensible per-optimizer learning rate, ends with a much lower loss than it started. Print the start and final loss for each.
 c. test_rosenbrock_decreases: every optimizer on f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2 from (-1.2, 1.0) for a fixed number of steps; assert final loss < start loss (not convergence to the optimum). Choose learning rates that are stable, print the final losses, and tell me honestly if an optimizer needed a very small learning rate or behaved erratically.
 d. test_updates_are_in_place: the array objects inside params are the same objects before and after step (check with `is`), their values change, and grads are not modified.
 e. test_multi_key_dict_matches_elementwise_rule: with params containing a 2D "W1" (3, 2) and a 1D "b1" (2,), one step of each optimizer equals the scalar rule applied elementwise (compute the expected arrays independently in the test).
 f. test_reset_restores_behaviour: run 5 steps, reset the optimizer, restore the original params, run the same 5 steps again; the parameter trajectory is identical (use the same gradient sequence).
 g. test_state_buffers: NUM_STATE_BUFFERS is 0, 1, 1, 1, 2 for SGD, SGDMomentum, RMSprop, AdaGrad, Adam, and the number of state arrays actually allocated per parameter matches it.
 h. test_adam_bias_correction: on the first step the Adam update magnitude is about lr for any non-zero gradient (check at least two different gradient values); and without bias correction it would be much smaller (show the number).
 i. test_adagrad_step_size_shrinks: with a constant gradient, AdaGrad's step size strictly decreases over steps, while plain SGD's stays constant.
 j. test_validation_errors: negative or zero lr, beta outside [0, 1), mismatched grads keys, mismatched grads shapes, and an unknown optimizer name each raise a clear ValueError.
 k. test_get_optimizer: every name in OPTIMIZER_NAMES returns the right class and works for one step.
 l. test_matches_torch_if_available (OPTIONAL): use pytest.importorskip("torch") so the test is skipped when torch is missing. For each optimizer, run 20 steps on a (3, 2) parameter with the same random gradient sequence (fixed seed) in this project's optimizer and in torch.optim with matching hyperparameters (SGD momentum 0.9 with dampening 0; RMSprop alpha=rho, eps=1e-8, no centering or momentum; Adagrad with eps=1e-10, lr_decay 0, initial accumulator 0; Adam betas (0.9, 0.999), eps 1e-8). Assert the parameters match within 1e-6. Tell me clearly in your report that torch is used for verification only and is not part of the submitted pipeline, and whether the test ran or was skipped.

FIGURE: write scripts/plot_optimizer_paths.py (use matplotlib's Agg backend; it must run with `python scripts/plot_optimizer_paths.py` from the repo root and import optimizers via `from src.optimizers import ...`) and run it to produce results/figures/optimizer_paths.png at 300 dpi: trajectories of all five optimizers from the SAME start on the elongated quadratic above (and, as a second panel, on Rosenbrock), drawn over contour lines, with start and minimum marked, a legend, axis labels and one consistent color per optimizer. Use a fixed number of steps and per-optimizer learning rates that you report in the script. Then LOOK at the figure and describe what it actually shows. Only claim theoretical behaviours (momentum overshoot or oscillation, AdaGrad slowing down, Adam's speed, SGD zig-zagging on the elongated direction) if you can see them in the picture; label anything else as a hypothesis, not a fact.

DOCUMENTATION: write docs/optimizers_math.md in clean Markdown with LaTeX: notation; the exact update equations of the five optimizers; for each one the number of extra buffers of size P, the approximate number of arithmetic operations per parameter per step (count them honestly and show how you counted), and the default hyperparameters; the time complexity of one step (O(P) for all) and why constants differ; and a short "which hyperparameters need tuning" note per optimizer. This will feed the report's complexity and optimizer-analysis sections.

When finished, RUN: python -m pytest tests/test_optimizers.py -v -s and show me the real, complete output. Do not claim a result you did not run.

HOW YOU MUST REPORT BACK, with these 8 headings, none skipped:
1. What you did (step by step, plain language)
2. Files created or changed (path + one-line purpose each)
3. How it works (teach it as if I must defend this in a viva)
4. Why you made these choices (alternatives considered)
5. How to verify it (exact commands and the output I should see)
6. What I should know / be careful about (assumptions, limitations, anything that could cost marks)
7. What to write in the report about this step (2-4 bullet points)
8. Suggested next step
In heading 3 or 6, give an intuitive explanation of each optimizer, when each tends to win or fail, and which hyperparameters would need fair tuning for a comparison. Be honest about anything that failed or that you are unsure about. Never invent results.


#Result

I'll work in /home/claude as the sandbox instructions say, starting with a check of what's installed.

Useful data. I want two more facts for the honest report. Where does plain SGD become unstable on Rosenbrock, and how does each optimizer do at its default learning rate?

1. What you did

This was run in a sandbox, not in your repository. I followed the SANDBOX MODE block: no git commands, no repo files read, no commits, and no src/__init__.py created (the tests ran without one).

I checked your hand-computed numbers (below).
I installed only pytest. numpy and matplotlib were already present.
I wrote src/optimizers.py with the five optimizers, the base class, OPTIMIZER_NAMES and get_optimizer.
I used a throwaway script in /tmp (not delivered) to try learning rates on both test functions, so the test rates are measured rather than guessed.
I wrote the 12 tests. One failed on the first run, and the cause was my own test tolerance (see section 6).
I wrote and ran the plotting script, looked at the image, and improved it once because Adam's line was hiding the others.
I wrote docs/optimizers_math.md and checked each "observed" number in it against the real runs.

Your hand-computed numbers are all correct. I verified each by hand before asserting it: SGD 0.95, momentum 0.95 then 0.855, RMSprop 0.683772, AdaGrad 0.9, Adam 0.9.

One claim in your spec is wrong for the default betas. It says that without bias correction Adam's first step would be much smaller. It is actually 3.162× larger: (1−β₁)/√(1−β₂) = 0.1/√0.001. Both moments are biased towards zero, but v is biased 1000× and m only 10×, so m/√v comes out too big. The test prints this: 0.316 uncorrected versus 0.100 corrected.

2. Files created or changed

Paths are relative to your repo root. I did not create src/__init__.py.

src/optimizers.py: base class, SGD, SGDMomentum, RMSprop, AdaGrad, Adam, OPTIMIZER_NAMES, get_optimizer.
tests/test_optimizers.py: tests a–l (24 test cases once parametrised).
scripts/plot_optimizer_paths.py: draws the two-panel trajectory figure.
results/figures/optimizer_paths.png: the figure, 4200×1860 px at 300 dpi.
docs/optimizers_math.md: equations, operation counts, complexity and tuning notes.
3. How it works

Structure.

Optimizer.__init__ validates lr and records the keys and shapes of params.
step() first checks that both params and grads still match those keys and shapes, then increments t, then calls the subclass's _update.
A failed check raises ValueError before anything changes. The tests confirm t stays 0 and params stay untouched.
Each subclass creates its zero-initialised buffers with _new_buffer().
reset() zeroes the buffers in place and sets t = 0.

In place. params[k] -= ... mutates the array object, so the harness's references stay valid. State buffers are rebound, which is fine because they are private.

Intuition, with when each wins or fails:

SGD takes a fixed multiple of the slope. It is simple and cheap, but it needs a small lr on elongated valleys and crawls along them.
Momentum is a heavy ball that smooths the zig-zag and speeds up along consistent directions. It can overshoot and oscillate, and it needs a smaller lr than SGD.
RMSprop gives each coordinate its own step size by dividing by a running RMS of recent gradients. With a fixed lr it hovers about lr away from the minimum instead of converging exactly.
AdaGrad is RMSprop with no forgetting, so its step shrinks like lr/√t. That helps with sparse features but can stall late in training.
Adam is smoothed direction (m) divided by smoothed size (√v), with bias correction. It is robust to the defaults on many problems, but I did not see it win here.

Fair tuning. Tune lr separately for every optimizer on the same grid, with the same epochs, batch sizes and initial weights. The best lr differs by orders of magnitude across optimizers. The other hyperparameters can stay at their defaults, but say that explicitly in the report.

4. Why you made these choices
A base class that checks and then calls _update. This puts validation in one place instead of five.
state_buffers is a public property. test_state_buffers needs to count the arrays actually allocated, not just read NUM_STATE_BUFFERS.
Test e uses an independent scalar math implementation. It applies the rule to one element at a time, so it doesn't share code with the optimizer.
Learning rates came from measured runs, not guesses. Quadratic rates: SGD 0.05, momentum 0.01, RMSprop 0.05, AdaGrad 0.5, Adam 0.1. Rosenbrock rates: 1e-3, 1e-3, 3e-3, 0.1, 0.02.
I picked AdaGrad 0.1 for Rosenbrock, not 0.5. At 0.5 it reaches a lower loss but spikes to 105 on the way, so I chose the stable value.
5. How to verify it

Run these from your repo root after copying the files in:

python -m pytest tests/test_optimizers.py -v -s
python scripts/plot_optimizer_paths.py

Real output from the sandbox: 23 passed, 1 skipped in 0.19s.

The one skip is test_matches_torch_if_available, with the reason could not import 'torch': No module named 'torch'. The full per-test output is in the tool log above. Key lines:

Quadratic final losses: SGD 9.8e-09, momentum 3.4e-08, RMSprop 8.1e-03, AdaGrad 1.7e-08, Adam 4.9e-08, all from a start loss of 58.
Rosenbrock final losses (start 24.2): SGD 7.8e-02, momentum 6.0e-09, RMSprop 5.1e-03, AdaGrad 3.2e-01, Adam 7.8e-04.
AdaGrad steps: 0.1, 0.0707, 0.0577, ..., 0.0316, exactly lr/√t. SGD's step stays at 0.05.
6. What I should know / be careful about
Re-run on your own machine before committing. All of this ran in my sandbox.
The torch test has never run. Torch is not installed here, and your rules said not to install it. I wrote the test to your spec, but its code is unverified. If you have torch locally, it is the most independent check of the update rules, so please run it. Torch is for verification only and is never imported by src/ or added to requirements.
A test failure in my own work. test_adam_bias_correction first failed because I used rel=1e-5 for a closed-form check. For g = 0.01, ε = 1e-8 is about 3e-5 relative to √v, so I loosened that one check to rel=1e-3 and commented why. It was not an optimizer bug.
Learning-rate behaviour, honestly:
SGD on Rosenbrock needed lr ≈ 1e-3. The loss stays monotone there but progress is slow (final 0.078). At 2e-3 and 3e-3 it rises above the start loss, peaking at 37 and 118, but did not produce NaN or infinity within 2000 steps.
At 1.5e-3 it did not exceed the start loss, so "unstable above ~1.5e-3" would overstate it.
AdaGrad at 1.0 peaked at 386 on the path.
Adam's default lr of 1e-3 was too small for the 2000-step Rosenbrock run (final 3.9), while 0.02 worked.
Momentum, RMSprop and Adam were non-monotone on Rosenbrock (the loss went up at times), but never above the start loss.
Not a benchmark. These are two 2-D functions and a small hand-picked rate grid. The figure is not a fair ranking of the optimizers, and it says nothing about the routing MLP.
Operation counts follow this implementation line by line. I counted + − × ÷ and √ as 1 each. Any claim about √ or ÷ being slower, or about memory traffic, is labelled a hypothesis in the doc. Nothing was timed.
What the figure shows. I looked at it before writing any of this:
Visible:
Momentum overshoots the minimum on the quadratic, ending at x ≈ −0.55, and swings in y between about +1.1 and −1.5. On Rosenbrock it wobbles across the valley early on.
SGD zig-zags in y for its first 2–3 steps, then crawls along y ≈ 0. It is at x ≈ 0.5 after 40 steps.
RMSprop, AdaGrad and Adam share the same initial diagonal path. Adam then dips to y ≈ −0.25.
On Rosenbrock all five follow the curved valley. The X marks show momentum ending on the minimum, Adam and RMSprop close to it, and SGD and AdaGrad still mid-valley.
Not visible, so hypotheses only:
Adam is not the fastest here. In the 40-step quadratic panel it ends at f = 0.89, behind AdaGrad (0.082) and SGD (0.13). I won't claim Adam's speed advantage from this figure.
AdaGrad's slowdown is not clearly visible in the picture. The evidence is the numeric step sizes in the test.
AdaGrad's lag on Rosenbrock may come from its accumulating sum, but with an untuned lr I can't separate that from a poor lr choice. At 0.5 it reached 0.015.
7. What to write in the report about this step
Five first-order optimizers (SGD, momentum, RMSprop, AdaGrad, Adam) were implemented from their update equations in NumPy only, behind one in-place step(params, grads) interface. This lets the harness swap them with identical epochs, batch sizes and initial weights.
Correctness was checked by hand-computed first steps, an element-wise scalar-rule comparison, in-place and reset tests, and a PyTorch comparison that is skipped when torch is absent. The torch comparison should be quoted only if you ran it yourself.
Each step costs O(P) time. The extra memory is 0, P, P, P and 2P floats, and the operation counts are 2, 4, 9, 7 and 14 per parameter in this implementation. Adam needs bias correction because m and v start at zero.
On two 2-D test functions the learning rate dominated the outcome (and different optimizers needed very different rates). This motivates tuning lr per optimizer in the main comparison rather than using defaults.
8. Suggested next step

Once the MLP branch is ready, write the training harness. It should use get_optimizer, sweep a learning-rate grid per optimizer with several seeds, and log loss per epoch. Run the torch comparison locally before then, since that is the one check I couldn't do.