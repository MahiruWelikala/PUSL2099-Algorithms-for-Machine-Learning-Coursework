"""Focused contract, numerical-gradient, and learning tests for ``src.mlp``."""

import numpy as np
import pytest

from src.mlp import MLP, copy_params, softmax


def test_param_keys_and_shapes():
    model = MLP([6, 5, 4, 3])
    params = model.init_params(11)
    assert list(params) == ["W1", "b1", "W2", "b2", "W3", "b3"]
    assert [p.shape for p in params.values()] == [(6, 5), (5,), (5, 4), (4,), (4, 3), (3,)]
    _, cache = model.forward(np.ones((7, 6)), params)
    grads = model.backward(cache, np.arange(7) % 3, params)
    assert list(grads) == list(params)
    assert all(grads[k].shape == params[k].shape for k in params)


def test_init_is_seeded_and_copy_is_independent():
    model = MLP([4, 8, 3])
    state_before = np.random.get_state()
    p1, p2, p3 = model.init_params(42), model.init_params(42), model.init_params(43)
    state_after = np.random.get_state()
    assert all(np.array_equal(p1[k], p2[k]) for k in p1)
    assert any(not np.array_equal(p1[k], p3[k]) for k in p1)
    assert all(np.array_equal(a, b) for a, b in zip(state_before[1:], state_after[1:]))
    duplicate = copy_params(p1)
    assert all(not np.shares_memory(p1[k], duplicate[k]) for k in p1)
    duplicate["W1"][0, 0] += 1
    assert duplicate["W1"][0, 0] != p1["W1"][0, 0]


def test_he_and_xavier_scale():
    fan_in, fan_out = 500, 400
    relu = MLP([fan_in, fan_out, 2], activation="relu").init_params(3)
    sigmoid = MLP([fan_in, fan_out, 2], activation="sigmoid").init_params(3)
    assert abs(relu["W1"].std() / np.sqrt(2 / fan_in) - 1) < 0.10
    assert abs(sigmoid["W1"].std() / np.sqrt(2 / (fan_in + fan_out)) - 1) < 0.10
    assert np.all(relu["b1"] == 0) and np.all(sigmoid["b1"] == 0)


def test_softmax_rows_sum_to_one_and_is_stable():
    logits = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]])
    probabilities = softmax(logits)
    assert np.all(np.isfinite(probabilities))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_uniform_prediction_loss_is_ln_k():
    model = MLP([2, 4, 5])
    params = model.init_params(1)
    logits = np.zeros((6, 5))
    assert model.loss(logits, np.array([0, 1, 2, 3, 4, 0]), params) == pytest.approx(np.log(5), abs=1e-9)


def _gradient_check(activation, l2, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(6, 4))
    y = rng.integers(0, 3, size=6)
    model = MLP([4, 5, 3], activation=activation, l2=l2)
    params = model.init_params(seed + 100)
    # Keep ReLU pre-activations away from their nondifferentiable zero point.
    if activation == "relu":
        for _ in range(100):
            _, cache = model.forward(X, params)
            if min(np.min(np.abs(cache["Z1"])), np.min(np.abs(cache["Z2"]))) > 1e-3:
                break
            X = rng.normal(size=(6, 4))
    _, analytic = model.loss_and_grads(X, y, params)
    epsilon = 1e-5
    max_relative_error = 0.0
    for key in params:
        for index in np.ndindex(params[key].shape):
            original = params[key][index]
            params[key][index] = original + epsilon
            plus_logits, _ = model.forward(X, params)
            plus = model.loss(plus_logits, y, params)
            params[key][index] = original - epsilon
            minus_logits, _ = model.forward(X, params)
            minus = model.loss(minus_logits, y, params)
            params[key][index] = original
            numerical = (plus - minus) / (2 * epsilon)
            denominator = max(1e-8, abs(numerical) + abs(analytic[key][index]))
            max_relative_error = max(max_relative_error, abs(numerical - analytic[key][index]) / denominator)
    print(f"{activation=}, {l2=}: maximum relative gradient error = {max_relative_error:.3e}")
    assert max_relative_error < 1e-5
    return max_relative_error


def test_gradient_check_relu():
    _gradient_check("relu", 0.0, 21)


def test_gradient_check_sigmoid():
    _gradient_check("sigmoid", 0.0, 22)


def test_gradient_check_with_l2():
    _gradient_check("relu", 0.07, 23)


def test_inplace_update_changes_output():
    model = MLP([3, 4, 2])
    params = model.init_params(7)
    X = np.ones((2, 3))
    before, _ = model.forward(X, params)
    params["W2"] -= 0.5
    after, _ = model.forward(X, params)
    assert not np.allclose(before, after)


def test_l2_changes_loss_and_grad():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(5, 3)), np.array([0, 1, 0, 1, 1])
    plain, regularized = MLP([3, 4, 2]), MLP([3, 4, 2], l2=0.2)
    params = plain.init_params(12)
    logits, cache = plain.forward(X, params)
    loss0, grad0 = plain.loss(logits, y, params), plain.backward(cache, y, params)
    loss1, grad1 = regularized.loss(logits, y, params), regularized.backward(cache, y, params)
    penalty = 0.1 * sum(np.sum(params[f"W{i}"] ** 2) for i in (1, 2))
    assert loss1 - loss0 == pytest.approx(penalty)
    for key in params:
        expected_shift = 0.2 * params[key] if key.startswith("W") else 0.0
        np.testing.assert_allclose(grad1[key] - grad0[key], expected_shift)


def test_overfit_20_samples():
    rng = np.random.default_rng(30)
    X, y = rng.normal(size=(20, 6)), rng.integers(0, 3, size=20)
    model = MLP([6, 48, 3], activation="relu")
    params = model.init_params(31)
    initial = model.loss_and_grads(X, y, params)[0]
    for _ in range(1800):
        loss, grads = model.loss_and_grads(X, y, params)
        for key in params:
            params[key] -= 0.08 * grads[key]
    assert loss < initial
    assert model.accuracy(X, y, params) >= 0.95


def test_predict_and_accuracy():
    model = MLP([2, 3, 3])
    params = model.init_params(8)
    params["W1"][:] = 0
    params["b1"][:] = 1
    params["W2"][:] = 0
    params["b2"][:] = [0, 3, 1]
    X, y = np.zeros((4, 2)), np.array([1, 0, 1, 2])
    predictions = model.predict(X, params)
    assert predictions.shape == (4,) and np.issubdtype(predictions.dtype, np.integer)
    assert np.all((predictions >= 0) & (predictions < 3))
    assert model.accuracy(X, y, params) == pytest.approx(np.mean(predictions == y))


def test_validation_errors():
    model = MLP([2, 3, 2])
    params = model.init_params(1)
    with pytest.raises(ValueError, match="X must have shape"):
        model.forward(np.ones((3, 4)), params)
    with pytest.raises(ValueError, match="labels must be"):
        model.loss(np.zeros((2, 2)), np.array([0, 2]), params)
    with pytest.raises(KeyError, match="params keys mismatch"):
        model.forward(np.ones((2, 2)), {"W1": params["W1"]})
    with pytest.raises(ValueError, match="activation"):
        MLP([2, 3, 2], activation="tanh")
