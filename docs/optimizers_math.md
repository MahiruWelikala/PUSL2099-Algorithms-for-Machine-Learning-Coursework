# Optimizers: mathematics, cost and tuning notes

This document describes the five hand-written optimizers in `src/optimizers.py`
(SGD, SGD with momentum, RMSprop, AdaGrad, Adam). It is meant as raw material for the
report's complexity and optimizer-analysis sections. Everything marked **observed** was
measured by running the code in this repository's tests or figure script; everything
marked **hypothesis** is standard theory that was not measured here.

## 1. Notation

| Symbol | Meaning |
|---|---|
| $P$ | total number of scalar parameters (sum of the sizes of all arrays in `params`) |
| $\theta_t \in \mathbb{R}^P$ | all parameters after $t$ steps (the dict of arrays, viewed as one long vector) |
| $g_t = \nabla_\theta L(\theta_{t-1})$ | gradient used in step $t$ (computed by the training code, passed in as `grads`) |
| $\eta$ | learning rate (`lr`) |
| $t \ge 1$ | step counter (`opt.t`, incremented once per call of `step`) |
| $g^2$, $\sqrt{\cdot}$, $/$ | always **element-wise**: every parameter is updated independently of the others |
| $\varepsilon$ | small constant that prevents division by zero |

All optimizers start with all state buffers equal to $0$ and the step counter at $0$.
Because every operation is element-wise, the arrays in `params` (2-D weights, 1-D biases)
can be treated as one long vector of length $P$.

## 2. Update equations

**SGD**

$$\theta_t = \theta_{t-1} - \eta\, g_t$$

**SGD with momentum** (classical, PyTorch convention with dampening 0; $\eta$ multiplies the velocity)

$$v_t = \beta\, v_{t-1} + g_t, \qquad \theta_t = \theta_{t-1} - \eta\, v_t, \qquad v_0 = 0$$

**RMSprop**

$$s_t = \rho\, s_{t-1} + (1-\rho)\, g_t^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta\, g_t}{\sqrt{s_t} + \varepsilon}, \qquad s_0 = 0$$

**AdaGrad**

$$G_t = G_{t-1} + g_t^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta\, g_t}{\sqrt{G_t} + \varepsilon}, \qquad G_0 = 0$$

**Adam**

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\, g_t, & m_0 &= 0\\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2, & v_0 &= 0\\
\hat m_t &= \frac{m_t}{1-\beta_1^{\,t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{\,t}}\\
\theta_t &= \theta_{t-1} - \frac{\eta\, \hat m_t}{\sqrt{\hat v_t} + \varepsilon}
\end{aligned}
$$

Note that $\varepsilon$ is added **outside** the square root in RMSprop, AdaGrad and Adam.

### Worked first step (used in `test_hand_computed_single_steps`)

With $\theta_0 = 1$, $g = 0.5$, $\eta = 0.1$:

| Optimizer | Intermediate values | $\theta_1$ |
|---|---|---|
| SGD | $0.1 \cdot 0.5 = 0.05$ | $0.95$ |
| Momentum ($\beta=0.9$) | $v = 0.5$ | $0.95$ (second step: $v = 0.95$, $\theta = 0.855$) |
| RMSprop ($\rho=0.9$) | $s = 0.025$, $\sqrt{s} = 0.158114$, step $= 0.316228$ | $0.683772$ |
| AdaGrad | $G = 0.25$, $\sqrt{G} = 0.5$, step $= 0.1$ | $0.9$ |
| Adam | $m = 0.05$, $v = 0.00025$, $\hat m = 0.5$, $\hat v = 0.25$, step $= 0.1$ | $0.9$ |

### Two consequences of the first step (derived from the equations, also checked in the tests)

* **Adam:** at $t=1$, $\hat m_1 = g$ and $\hat v_1 = g^2$, so the step is $\eta\, g/(|g|+\varepsilon) \approx \eta\,\mathrm{sign}(g)$.
  The first Adam step has size $\approx\eta$ for any non-zero gradient (`test_adam_bias_correction`).
* **Without bias correction the first step is *larger*, not smaller.** Using $m_1 = (1-\beta_1)g$ and $v_1 = (1-\beta_2)g^2$ directly,
  the step would be $\eta\,\frac{1-\beta_1}{\sqrt{1-\beta_2}} = \eta \cdot \frac{0.1}{\sqrt{0.001}} = 3.162\,\eta$ for the default betas
  (**observed** in the test: 0.316 versus the corrected 0.100 for $\eta=0.1$). Each moment is biased towards zero, but $v$ is biased by a factor
  1000 while $m$ is biased by only 10, so the ratio $m/\sqrt v$ comes out too large.
  (With other beta pairs, e.g. $\beta_2 = 0.9$, the uncorrected step *would* be smaller; the direction of the error depends on $\beta_1,\beta_2$.)
* **RMSprop has no bias correction**, and its first step is $\eta\,\mathrm{sign}(g)/\sqrt{1-\rho} = 3.162\,\eta$ for $\rho=0.9$ (this is the 0.316 above).
  AdaGrad's first step is $\eta\,\mathrm{sign}(g)$.

## 3. Memory, arithmetic and defaults

### How the operations were counted

* One **+, −, ×, ÷ or $\sqrt{\cdot}$ on one parameter counts as 1 operation**.
* Quantities that depend only on scalars ($1-\rho$, $1-\beta_1^t$, $1-\beta_2^t$, $\eta$) are computed **once per step**, not once per parameter, so they are not counted.
* The count follows the code in `src/optimizers.py` line by line (a straightforward implementation, no algebraic tricks, no fused operations).
  Memory reads and writes are not counted as operations. The counts therefore describe *this* code, not the minimum possible.

| Optimizer | Operations counted per parameter per step | Total |
|---|---|---|
| SGD | $\eta g$ (1 ×) · $\theta-\cdot$ (1 −) | **2** |
| Momentum | $\beta v$ (1) · $+g$ (1) · $\eta v$ (1) · $\theta-\cdot$ (1) | **4** |
| RMSprop | for $s$: $(1-\rho)g\cdot g$ (2 ×), $\rho s$ (1), sum (1) = 4 · for $\theta$: $\sqrt s$ (1), $+\varepsilon$ (1), $\eta g$ (1), ÷ (1), − (1) = 5 | **9** |
| AdaGrad | for $G$: $g\cdot g$ (1), sum (1) = 2 · for $\theta$: $\sqrt G$ (1), $+\varepsilon$ (1), $\eta g$ (1), ÷ (1), − (1) = 5 | **7** |
| Adam | for $m$: $\beta_1 m$ (1), $(1-\beta_1)g$ (1), sum (1) = 3 · for $v$: $(1-\beta_2)g\cdot g$ (2), $\beta_2 v$ (1), sum (1) = 4 · $\hat m$ (1 ÷), $\hat v$ (1 ÷) = 2 · $\sqrt{\hat v}$ (1), $+\varepsilon$ (1) = 2 · $\eta\hat m$ (1), ÷ (1), − (1) = 3 | **14** |

### Summary table

| Optimizer | Extra buffers (each of size $P$) | Extra memory | Ops / parameter / step | Default hyperparameters |
|---|---|---|---|---|
| SGD | 0 | $0$ | 2 | $\eta = 0.01$ |
| SGD + momentum | 1 ($v$) | $P$ | 4 | $\eta = 0.01$, $\beta = 0.9$ |
| RMSprop | 1 ($s$) | $P$ | 9 | $\eta = 0.001$, $\rho = 0.9$, $\varepsilon = 10^{-8}$ |
| AdaGrad | 1 ($G$) | $P$ | 7 | $\eta = 0.01$, $\varepsilon = 10^{-10}$ |
| Adam | 2 ($m$, $v$) + scalar counter $t$ | $2P$ | 14 | $\eta = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$ |

(The defaults are the values hard-wired in the class constructors; they are starting points, not tuned values.)

## 4. Time and space complexity

* **Time per step: $O(P)$ for all five optimizers.** Each parameter is touched a constant number of times and no parameter interacts with another one.
  There are no loops over the data, no matrix products and no sorting inside `step`. (The Python loop is over the dict keys, i.e. over the arrays; the work inside is NumPy element-wise work on all $P$ numbers.)
* **Extra space: $O(P)$ for all except SGD** (which needs none): $0,\,P,\,P,\,P,\,2P$ floats. Adam stores two extra vectors in addition to the parameters themselves.
* **Why the constants differ:** the number of element-wise operations per parameter is 2, 4, 9, 7, 14 (table above). Beyond that count:
  * $\sqrt{\cdot}$ and division are in general more expensive than additions and multiplications on a CPU (**hypothesis**, not timed here), and RMSprop, AdaGrad and Adam each need one of each per parameter, SGD and momentum need none.
  * Memory traffic per parameter (hypothesis that this dominates for large $P$): SGD reads $\theta, g$ and writes $\theta$ (3 accesses); Adam reads $\theta, g, m, v$ and writes $\theta, m, v$ (7 accesses).
  * The straightforward NumPy implementation also creates temporary arrays, which adds allocation cost that the operation count does not show.
* **Relative to the rest of training:** a dense-MLP forward and backward pass costs about $O(B\,P)$ for a batch of size $B$ (each weight is used a constant number of times per example), so the optimizer step ($O(P)$) is a small fraction of an epoch's cost when $B$ is large, and a larger fraction when $B$ is small. *Wall-clock time per step was not measured in this task.*
* **Reset:** `reset()` is also $O(P)$ for stateful optimizers (it zeroes the buffers in place).

## 5. Which hyperparameters need tuning

General rule for a fair comparison: tune the **learning rate** of each optimizer separately (on a validation measure, with the same grid ratio, epochs, batch size and initial weights for all), because the best learning rates differ by orders of magnitude between optimizers. The other hyperparameters can usually stay at their defaults, but say so explicitly in the report.

* **SGD**: only $\eta$. On a quadratic with largest curvature $L$ (here $L=25$) gradient descent is stable only for $\eta < 2/L = 0.08$ (theory). **Observed:** on Rosenbrock the loss stayed monotone at $\eta = 10^{-3}$, but rose above the starting loss for $\eta \ge 2\cdot10^{-3}$ (peak 37 at $2\cdot10^{-3}$, 118 at $3\cdot10^{-3}$) in 2000 steps without becoming NaN/inf. Progress at $\eta = 10^{-3}$ was slow (final $f = 0.078$).
* **SGD + momentum**: $\eta$ and $\beta$ ($0.9$ is the conventional choice). For steady gradients the effective step is about $\eta/(1-\beta)$ ($=10\,\eta$ at $\beta=0.9$), so the best $\eta$ is smaller than for plain SGD. **Observed** in the figure: with $\eta=0.01$ on the quadratic it overshoots the minimum and oscillates; on Rosenbrock with $\eta=10^{-3}$ it wobbles across the valley early on, yet finished closest to the minimum of all five.
* **RMSprop**: $\eta$ is the important one; $\rho$ and $\varepsilon$ are secondary. Since $g/\sqrt{s}\approx 1$ for steady gradients, each coordinate moves by about $\eta$ per step regardless of gradient size, so with a fixed $\eta$ it hovers at a distance of about $\eta$ from the minimum instead of converging exactly (**observed** on the quadratic: final loss $8\cdot10^{-3}$ at $\eta = 0.05$ and $3\cdot10^{-2}$ at $\eta=0.1$, but only $2.1$ at $\eta = 0.01$ in 200 steps because it is then too slow).
* **AdaGrad**: $\eta$ (needs to be larger than for the others here: 0.1 to 1 in our test runs) and $\varepsilon$. Since $G_t$ only grows, the step size shrinks like $1/\sqrt{t}$ for a constant gradient (**observed**: steps $0.1, 0.0707, 0.0577, \dots, 0.0316$ in `test_adagrad_step_size_shrinks`, exactly $\eta/\sqrt t$). With a too-small $\eta$ it can stall before reaching the minimum; with a large $\eta$ it can spike early (**observed** on Rosenbrock: $\eta=0.5$ reached $f=0.015$ but the loss rose to 105 on the way; $\eta = 1$ peaked at 386).
* **Adam**: $\eta$ matters most; $\beta_1,\beta_2,\varepsilon$ rarely need tuning. **Observed:** the default $\eta = 10^{-3}$ was too small for the 2000-step Rosenbrock run (final $f = 3.9$) whereas $\eta=0.02$ reached $7.8\cdot10^{-4}$. So "defaults" are not automatically fair across optimizers, which is the reason to tune $\eta$ for every optimizer.

## 6. Limits of these statements

* All "observed" numbers come from two deterministic 2-D test functions and a small hand-picked learning-rate grid; they are illustrations, not a benchmark of the optimizers on the routing MLP.
* Operation counts are for this implementation; fused or algebraically simplified implementations can use fewer.
* No wall-clock timing was done. Any statement about relative speed of operations (square roots, divisions, memory traffic) is labelled as a hypothesis above.
