"""Tests for src/optimizers.py (NumPy only, except one optional PyTorch check).

Run from the repo root:   python -m pytest tests/test_optimizers.py -v -s
"""

import math

import numpy as np
import pytest

from src.optimizers import (
    OPTIMIZER_NAMES,
    AdaGrad,
    Adam,
    Optimizer,
    RMSprop,
    SGD,
    SGDMomentum,
    get_optimizer,
)

# name -> class, used by several tests
CLASS_OF = {
    "sgd": SGD,
    "momentum": SGDMomentum,
    "rmsprop": RMSprop,
    "adagrad": AdaGrad,
    "adam": Adam,
}


# --------------------------------------------------------------------------- #
# Test functions (2D) and their gradients
# --------------------------------------------------------------------------- #
def quad_loss(p):
    """Elongated quadratic f(x, y) = 0.5 * (x^2 + 25 y^2); minimum 0 at (0, 0)."""
    x, y = p
    return 0.5 * (x * x + 25.0 * y * y)


def quad_grad(p):
    x, y = p
    return np.array([x, 25.0 * y])  # (df/dx, df/dy)


def rosen_loss(p):
    """Rosenbrock f(x, y) = (1 - x)^2 + 100 (y - x^2)^2; minimum 0 at (1, 1)."""
    x, y = p
    return (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2


def rosen_grad(p):
    x, y = p
    dfdx = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x)
    dfdy = 200.0 * (y - x * x)
    return np.array([dfdx, dfdy])


def run_on_function(name, lr, loss, grad, start, n_steps):
    """Run an optimizer on a 2D function; return (losses incl. start, final point)."""
    params = {"x": np.array(start, dtype=float)}
    opt = get_optimizer(name, params, lr)
    losses = [loss(params["x"])]
    for _ in range(n_steps):
        opt.step(params, {"x": grad(params["x"])})  # gradient at the current point
        losses.append(loss(params["x"]))
    return np.array(losses), params["x"].copy()


# --------------------------------------------------------------------------- #
# a. hand-computed single steps
# --------------------------------------------------------------------------- #
def test_hand_computed_single_steps():
    """theta = 1.0, g = 0.5, lr = 0.1; expected values worked out by hand below."""
    g = {"x": np.array([0.5])}

    def fresh():
        return {"x": np.array([1.0])}

    # --- SGD: theta - lr*g = 1.0 - 0.1*0.5 = 1.0 - 0.05 = 0.95
    p = fresh()
    SGD(p, lr=0.1).step(p, g)
    np.testing.assert_allclose(p["x"], [0.95], rtol=0, atol=1e-6)

    # --- SGDMomentum (beta 0.9): v = 0.9*0 + 0.5 = 0.5 ; theta = 1.0 - 0.1*0.5 = 0.95
    p = fresh()
    mom = SGDMomentum(p, lr=0.1, beta=0.9)
    mom.step(p, g)
    np.testing.assert_allclose(p["x"], [0.95], rtol=0, atol=1e-6)
    # second step, same gradient: v = 0.9*0.5 + 0.5 = 0.95 ; theta = 0.95 - 0.1*0.95 = 0.855
    mom.step(p, g)
    np.testing.assert_allclose(mom.v["x"], [0.95], rtol=0, atol=1e-6)
    np.testing.assert_allclose(p["x"], [0.855], rtol=0, atol=1e-6)

    # --- RMSprop (rho 0.9, eps 1e-8):
    #     s = 0.9*0 + 0.1*0.5^2 = 0.1*0.25 = 0.025 ; sqrt(s) = 0.158114
    #     step = lr*g/(sqrt(s)+eps) = 0.1*0.5/0.158114 = 0.316228
    #     theta = 1.0 - 0.316228 = 0.683772
    p = fresh()
    RMSprop(p, lr=0.1, rho=0.9, eps=1e-8).step(p, g)
    np.testing.assert_allclose(p["x"], [0.683772], rtol=0, atol=1e-6)

    # --- AdaGrad: G = 0 + 0.5^2 = 0.25 ; sqrt(G) = 0.5
    #     step = 0.1*0.5/0.5 = 0.1 ; theta = 1.0 - 0.1 = 0.9
    p = fresh()
    AdaGrad(p, lr=0.1).step(p, g)
    np.testing.assert_allclose(p["x"], [0.9], rtol=0, atol=1e-6)

    # --- Adam (beta1 0.9, beta2 0.999): t = 1
    #     m = 0.9*0 + 0.1*0.5 = 0.05 ; v = 0.999*0 + 0.001*0.25 = 0.00025
    #     m_hat = 0.05/(1-0.9) = 0.5 ; v_hat = 0.00025/(1-0.999) = 0.25 ; sqrt(v_hat) = 0.5
    #     step = 0.1*0.5/0.5 = 0.1 ; theta = 1.0 - 0.1 = 0.9
    p = fresh()
    adam = Adam(p, lr=0.1)
    adam.step(p, g)
    np.testing.assert_allclose(adam.m["x"], [0.05], rtol=0, atol=1e-12)
    np.testing.assert_allclose(adam.v["x"], [0.00025], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p["x"], [0.9], rtol=0, atol=1e-6)


# --------------------------------------------------------------------------- #
# b. elongated quadratic
# --------------------------------------------------------------------------- #
QUAD_LR = {"sgd": 0.05, "momentum": 0.01, "rmsprop": 0.05, "adagrad": 0.5, "adam": 0.1}
QUAD_STEPS = 200


def test_quadratic_decreases():
    start = (4.0, 2.0)
    print(f"\nQuadratic f = 0.5(x^2+25y^2), start {start}, {QUAD_STEPS} steps")
    for name in OPTIMIZER_NAMES:
        losses, end = run_on_function(name, QUAD_LR[name], quad_loss, quad_grad, start, QUAD_STEPS)
        print(f"  {name:9s} lr={QUAD_LR[name]:<5} start loss={losses[0]:9.4f}  final loss={losses[-1]:.3e}")
        # "much lower": less than 1% of the starting loss
        assert losses[-1] < 0.01 * losses[0], f"{name} did not decrease the quadratic loss enough"


# --------------------------------------------------------------------------- #
# c. Rosenbrock
# --------------------------------------------------------------------------- #
ROSEN_LR = {"sgd": 1e-3, "momentum": 1e-3, "rmsprop": 3e-3, "adagrad": 0.1, "adam": 0.02}
ROSEN_STEPS = 2000


def test_rosenbrock_decreases():
    start = (-1.2, 1.0)
    print(f"\nRosenbrock, start {start}, {ROSEN_STEPS} steps (start loss {rosen_loss(np.array(start)):.3f})")
    for name in OPTIMIZER_NAMES:
        losses, end = run_on_function(name, ROSEN_LR[name], rosen_loss, rosen_grad, start, ROSEN_STEPS)
        monotone = bool(np.all(np.diff(losses) <= 1e-12))  # did the loss ever go up?
        print(
            f"  {name:9s} lr={ROSEN_LR[name]:<6} final loss={losses[-1]:.3e}  "
            f"max loss on path={losses.max():8.3f}  loss never increased={monotone}  end={np.round(end, 4)}"
        )
        assert losses[-1] < losses[0], f"{name} did not decrease the Rosenbrock loss"
        assert np.all(np.isfinite(losses)), f"{name} produced NaN/inf"


# --------------------------------------------------------------------------- #
# d. in-place contract
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", OPTIMIZER_NAMES)
def test_updates_are_in_place(name):
    rng = np.random.default_rng(0)
    params = {"W1": rng.normal(size=(3, 2)), "b1": rng.normal(size=(2,))}
    grads = {k: rng.normal(size=v.shape) for k, v in params.items()}
    objs_before = {k: v for k, v in params.items()}  # references to the same arrays
    vals_before = {k: v.copy() for k, v in params.items()}
    grads_before = {k: v.copy() for k, v in grads.items()}

    opt = get_optimizer(name, params, 0.1)
    opt.step(params, grads)

    for k in params:
        assert params[k] is objs_before[k], f"{name}: params['{k}'] was rebound, not updated in place"
        assert not np.array_equal(params[k], vals_before[k]), f"{name}: params['{k}'] did not change"
        assert np.array_equal(grads[k], grads_before[k]), f"{name}: grads['{k}'] was modified"


# --------------------------------------------------------------------------- #
# e. multi-key dict == scalar rule applied element by element
# --------------------------------------------------------------------------- #
# One step from zero state, written for ONE scalar (pure Python math, no NumPy arrays),
# so the expected values are computed independently of the optimizer code.
def _scalar_sgd(theta, g, lr):
    return theta - lr * g


def _scalar_momentum(theta, g, lr, beta=0.9):
    v = beta * 0.0 + g
    return theta - lr * v


def _scalar_rmsprop(theta, g, lr, rho=0.9, eps=1e-8):
    s = rho * 0.0 + (1 - rho) * g * g
    return theta - lr * g / (math.sqrt(s) + eps)


def _scalar_adagrad(theta, g, lr, eps=1e-10):
    big_g = 0.0 + g * g
    return theta - lr * g / (math.sqrt(big_g) + eps)


def _scalar_adam(theta, g, lr, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * 0.0 + (1 - b1) * g
    v = b2 * 0.0 + (1 - b2) * g * g
    m_hat = m / (1 - b1 ** 1)
    v_hat = v / (1 - b2 ** 1)
    return theta - lr * m_hat / (math.sqrt(v_hat) + eps)


SCALAR_RULE = {
    "sgd": _scalar_sgd,
    "momentum": _scalar_momentum,
    "rmsprop": _scalar_rmsprop,
    "adagrad": _scalar_adagrad,
    "adam": _scalar_adam,
}


@pytest.mark.parametrize("name", OPTIMIZER_NAMES)
def test_multi_key_dict_matches_elementwise_rule(name):
    rng = np.random.default_rng(1)
    params = {"W1": rng.normal(size=(3, 2)), "b1": rng.normal(size=(2,))}
    grads = {"W1": rng.normal(size=(3, 2)), "b1": rng.normal(size=(2,))}
    lr = 0.05

    # expected arrays: apply the scalar rule to every single element
    expected = {}
    for key, arr in params.items():
        exp = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            exp[idx] = SCALAR_RULE[name](float(arr[idx]), float(grads[key][idx]), lr)
        expected[key] = exp

    get_optimizer(name, params, lr).step(params, grads)  # optimizer under test
    for key in params:
        np.testing.assert_allclose(params[key], expected[key], rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# f. reset restores behaviour
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", OPTIMIZER_NAMES)
def test_reset_restores_behaviour(name):
    rng = np.random.default_rng(2)
    params = {"W1": rng.normal(size=(3, 2)), "b1": rng.normal(size=(2,))}
    original = {k: v.copy() for k, v in params.items()}
    grad_seq = [{k: rng.normal(size=v.shape) for k, v in params.items()} for _ in range(5)]

    def run5(opt):
        """Take the 5 steps; return a copy of the parameters after every step."""
        traj = []
        for g in grad_seq:
            opt.step(params, g)
            traj.append({k: v.copy() for k, v in params.items()})
        return traj

    def restore_params():
        for k in params:
            params[k][...] = original[k]  # put the original values back, in place

    opt = get_optimizer(name, params, 0.05)
    first = run5(opt)

    opt.reset()  # zero buffers and step counter
    assert opt.t == 0
    for buf in opt.state_buffers:
        assert all(np.all(arr == 0.0) for arr in buf.values())
    restore_params()
    second = run5(opt)

    for a, b in zip(first, second):
        for k in a:
            assert np.array_equal(a[k], b[k]), f"{name}: trajectory differs after reset"

    # control: WITHOUT reset, a stateful optimizer must behave differently
    if CLASS_OF[name].NUM_STATE_BUFFERS > 0:
        restore_params()
        third = run5(opt)  # state left over from the second run
        assert not all(np.array_equal(a[k], b[k]) for a, b in zip(first, third) for k in a), (
            f"{name}: control failed, leftover state had no effect"
        )


# --------------------------------------------------------------------------- #
# g. state buffers
# --------------------------------------------------------------------------- #
def test_state_buffers():
    expected_counts = {"sgd": 0, "momentum": 1, "rmsprop": 1, "adagrad": 1, "adam": 2}
    params = {"W1": np.ones((3, 2)), "b1": np.ones(2)}
    for name in OPTIMIZER_NAMES:
        cls = CLASS_OF[name]
        assert cls.NUM_STATE_BUFFERS == expected_counts[name]
        opt = get_optimizer(name, params, 0.1)
        assert len(opt.state_buffers) == cls.NUM_STATE_BUFFERS  # buffers really allocated
        for buf in opt.state_buffers:  # each buffer mirrors params and starts at zero
            assert set(buf.keys()) == set(params.keys())
            for key in params:
                assert buf[key].shape == params[key].shape
                assert np.all(buf[key] == 0.0)
    assert Optimizer.NUM_STATE_BUFFERS == 0  # base class has none


# --------------------------------------------------------------------------- #
# h. Adam bias correction
# --------------------------------------------------------------------------- #
def test_adam_bias_correction():
    """First Adam step has magnitude ~lr for ANY non-zero gradient.

    Note: the spec said that WITHOUT bias correction the first step "would be much
    smaller". With the default betas (0.9, 0.999) that is not what happens: the
    uncorrected first step is (1-beta1)/sqrt(1-beta2) * lr = 3.162 * lr, i.e.
    LARGER. (m and v are each biased towards 0, but v is biased far more, 1000x
    versus 10x, so the ratio m/sqrt(v) comes out too big.) This test checks that.
    """
    lr, b1, b2, eps = 0.1, 0.9, 0.999, 1e-8
    print("\nAdam first-step size (theta0 = 1.0, lr = 0.1):")
    for g in [0.5, 0.01, -3.0, 100.0]:
        params = {"x": np.array([1.0])}
        Adam(params, lr=lr).step(params, {"x": np.array([g])})
        step_size = abs(params["x"][0] - 1.0)  # what the optimizer really did

        # same first step but WITHOUT bias correction (computed here, not by the class)
        m = (1 - b1) * g  # = 0.1 g, i.e. 10x too small
        v = (1 - b2) * g * g  # = 0.001 g^2, i.e. 1000x too small
        uncorrected = lr * abs(m) / (math.sqrt(v) + eps)

        print(f"  g={g:>7}: corrected |step| = {step_size:.6f}   uncorrected |step| = {uncorrected:.6f}")
        # corrected step is lr (up to the tiny eps effect); sign is opposite to g
        assert step_size == pytest.approx(lr, rel=1e-5)
        assert np.sign(params["x"][0] - 1.0) == -np.sign(g)
        # uncorrected would be (1-b1)/sqrt(1-b2) * lr = 3.162 * lr: very different.
        # rel=1e-3 (not tighter) because for tiny g, eps = 1e-8 is not negligible next to
        # sqrt(v) = 3.2e-4 (for g = 0.01) and shifts the result by about 3e-5 (relative).
        assert uncorrected == pytest.approx(lr * (1 - b1) / math.sqrt(1 - b2), rel=1e-3)
        assert uncorrected > 3 * step_size


# --------------------------------------------------------------------------- #
# i. AdaGrad step sizes shrink, SGD's do not
# --------------------------------------------------------------------------- #
def test_adagrad_step_size_shrinks():
    lr, g = 0.1, np.array([0.5])
    p_ada, p_sgd = {"x": np.array([10.0])}, {"x": np.array([10.0])}
    ada, sgd = AdaGrad(p_ada, lr=lr), SGD(p_sgd, lr=lr)
    ada_steps, sgd_steps = [], []
    for _ in range(10):
        before_a, before_s = p_ada["x"][0], p_sgd["x"][0]
        ada.step(p_ada, {"x": g})  # same constant gradient every step
        sgd.step(p_sgd, {"x": g})
        ada_steps.append(abs(p_ada["x"][0] - before_a))
        sgd_steps.append(abs(p_sgd["x"][0] - before_s))
    print("\nAdaGrad step sizes:", np.round(ada_steps, 5))
    print("SGD     step sizes:", np.round(sgd_steps, 5))
    assert all(a > b for a, b in zip(ada_steps, ada_steps[1:])), "AdaGrad steps must strictly decrease"
    # with constant g: G = t g^2, so the step is lr / sqrt(t)
    expected = [lr / math.sqrt(t) for t in range(1, 11)]
    np.testing.assert_allclose(ada_steps, expected, rtol=1e-8)
    np.testing.assert_allclose(sgd_steps, [lr * 0.5] * 10, rtol=1e-12)  # constant


# --------------------------------------------------------------------------- #
# j. validation errors
# --------------------------------------------------------------------------- #
def test_validation_errors():
    p = {"W1": np.ones((3, 2)), "b1": np.ones(2)}
    ok_grads = {"W1": np.ones((3, 2)), "b1": np.ones(2)}

    # learning rate must be > 0 (checked for every class)
    for name in OPTIMIZER_NAMES:
        for bad_lr in (0, 0.0, -0.1):
            with pytest.raises(ValueError, match="lr"):
                get_optimizer(name, p, bad_lr)

    # betas / rho outside [0, 1)
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="beta"):
            SGDMomentum(p, lr=0.1, beta=bad)
        with pytest.raises(ValueError, match="rho"):
            RMSprop(p, lr=0.1, rho=bad)
        with pytest.raises(ValueError, match="beta1"):
            Adam(p, lr=0.1, beta1=bad)
        with pytest.raises(ValueError, match="beta2"):
            Adam(p, lr=0.1, beta2=bad)

    # eps must be > 0
    for cls in (RMSprop, AdaGrad, Adam):
        with pytest.raises(ValueError, match="eps"):
            cls(p, lr=0.1, eps=0.0)

    # grads with wrong keys / wrong shapes / params that no longer match
    for name in OPTIMIZER_NAMES:
        opt = get_optimizer(name, p, 0.1)
        with pytest.raises(ValueError, match="keys"):
            opt.step(p, {"W1": np.ones((3, 2))})  # missing "b1"
        with pytest.raises(ValueError, match="keys"):
            opt.step(p, {**ok_grads, "extra": np.ones(1)})  # extra key
        with pytest.raises(ValueError, match="shape"):
            opt.step(p, {"W1": np.ones((2, 3)), "b1": np.ones(2)})  # transposed shape
        with pytest.raises(ValueError, match="shape"):
            opt.step(p, {"W1": np.ones((3, 2)), "b1": np.ones(3)})  # wrong length
        with pytest.raises(ValueError, match="params"):
            opt.step({"W1": np.ones((3, 2)), "b1": np.ones(5)}, ok_grads)  # params changed shape
        assert opt.t == 0, "a failed step must not advance the step counter"
        assert np.all(p["W1"] == 1.0), "a failed step must not change params"

    # unknown optimizer name
    with pytest.raises(ValueError, match="Unknown optimizer"):
        get_optimizer("lion", p, 0.1)


# --------------------------------------------------------------------------- #
# k. get_optimizer
# --------------------------------------------------------------------------- #
def test_get_optimizer():
    assert OPTIMIZER_NAMES == ["sgd", "momentum", "rmsprop", "adagrad", "adam"]
    for name in OPTIMIZER_NAMES:
        params = {"x": np.array([1.0, -2.0])}
        opt = get_optimizer(name, params, 0.01)
        assert type(opt) is CLASS_OF[name]
        before = params["x"].copy()
        opt.step(params, {"x": np.array([0.3, -0.7])})
        assert not np.array_equal(params["x"], before), f"{name}: step changed nothing"
    # extra hyperparameters are forwarded
    opt = get_optimizer("momentum", {"x": np.ones(1)}, 0.1, beta=0.5)
    assert opt.beta == 0.5


# --------------------------------------------------------------------------- #
# l. OPTIONAL: compare with torch.optim (verification only; torch is NOT part of
#    the project pipeline and is never imported by src/)
# --------------------------------------------------------------------------- #
def test_matches_torch_if_available():
    torch = pytest.importorskip("torch")  # skipped when torch is not installed

    lr, n_steps = 0.01, 20
    rng = np.random.default_rng(3)
    theta0 = rng.normal(size=(3, 2))
    grad_seq = [rng.normal(size=(3, 2)) for _ in range(n_steps)]

    # (our name, our hyperparameters, function that builds the matching torch optimizer)
    cases = {
        "sgd": ({}, lambda p: torch.optim.SGD([p], lr=lr)),
        "momentum": ({"beta": 0.9}, lambda p: torch.optim.SGD([p], lr=lr, momentum=0.9, dampening=0)),
        "rmsprop": (
            {"rho": 0.9, "eps": 1e-8},
            lambda p: torch.optim.RMSprop([p], lr=lr, alpha=0.9, eps=1e-8, centered=False, momentum=0),
        ),
        "adagrad": (
            {"eps": 1e-10},
            lambda p: torch.optim.Adagrad([p], lr=lr, lr_decay=0, initial_accumulator_value=0, eps=1e-10),
        ),
        "adam": (
            {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
            lambda p: torch.optim.Adam([p], lr=lr, betas=(0.9, 0.999), eps=1e-8),
        ),
    }
    for name, (hyper, make_torch) in cases.items():
        ours = {"W": theta0.copy()}
        opt = get_optimizer(name, ours, lr, **hyper)
        tp = torch.tensor(theta0.copy(), dtype=torch.float64, requires_grad=True)
        topt = make_torch(tp)
        for g in grad_seq:
            opt.step(ours, {"W": g.copy()})
            tp.grad = torch.tensor(g.copy(), dtype=torch.float64)  # same gradient for torch
            topt.step()
        np.testing.assert_allclose(ours["W"], tp.detach().numpy(), rtol=0, atol=1e-6, err_msg=name)
        print(f"  {name:9s} matches torch.optim within 1e-6")
