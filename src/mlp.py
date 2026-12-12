"""A small, fully connected NumPy multilayer perceptron for classification."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Return row-wise softmax probabilities for ``(B, K)`` logits."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"logits must have shape (B, K); got {values.shape}")
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def copy_params(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Deep-copy each parameter array into a new dictionary."""
    return {key: np.array(value, dtype=np.float64, copy=True) for key, value in params.items()}


class MLP:
    """Fully connected classifier with configurable hidden layers and activation.

    Args:
        layer_sizes: Widths ``[n_0, n_1, ..., n_L]``; at least one hidden layer.
        activation: Hidden activation, either ``"relu"`` or ``"sigmoid"``.
        l2: Nonnegative coefficient for ``0.5 * l2 * sum(W**2)`` (weights only).
    """

    def __init__(self, layer_sizes: list[int] | tuple[int, ...], activation: str = "relu", l2: float = 0.0):
        if activation not in ("relu", "sigmoid"):
            raise ValueError("activation must be 'relu' or 'sigmoid'")
        if len(layer_sizes) < 3 or any(not isinstance(n, (int, np.integer)) or n <= 0 for n in layer_sizes):
            raise ValueError("layer_sizes must contain positive integers for input, hidden, and output layers")
        if l2 < 0:
            raise ValueError("l2 must be nonnegative")
        self.layer_sizes = tuple(int(n) for n in layer_sizes)
        self.activation = activation
        self.l2 = float(l2)
        self.num_layers = len(self.layer_sizes) - 1

    def init_params(self, seed: int | None = None) -> dict[str, np.ndarray]:
        """Create seeded float64 parameters without touching NumPy's global RNG."""
        rng = np.random.default_rng(seed)
        params: dict[str, np.ndarray] = {}
        for layer in range(1, self.num_layers + 1):
            fan_in, fan_out = self.layer_sizes[layer - 1:layer + 1]
            if self.activation == "relu":
                std = np.sqrt(2.0 / fan_in)
            else:
                std = np.sqrt(2.0 / (fan_in + fan_out))
            params[f"W{layer}"] = rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float64)
            params[f"b{layer}"] = np.zeros(fan_out, dtype=np.float64)
        return params

    def _validate_params(self, params: dict[str, np.ndarray]) -> None:
        expected = {name for layer in range(1, self.num_layers + 1) for name in (f"W{layer}", f"b{layer}")}
        actual = set(params)
        if actual != expected:
            missing, extra = sorted(expected - actual), sorted(actual - expected)
            raise KeyError(f"params keys mismatch; missing={missing}, unexpected={extra}")
        for layer in range(1, self.num_layers + 1):
            expected_shapes = {f"W{layer}": (self.layer_sizes[layer - 1], self.layer_sizes[layer]),
                               f"b{layer}": (self.layer_sizes[layer],)}
            for key, shape in expected_shapes.items():
                if not isinstance(params[key], np.ndarray) or params[key].shape != shape:
                    got = getattr(params[key], "shape", None)
                    raise ValueError(f"params['{key}'] must have shape {shape}; got {got}")

    def _validate_X(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.layer_sizes[0]:
            raise ValueError(f"X must have shape (B, {self.layer_sizes[0]}); got {values.shape}")
        if values.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        return values

    def _validate_y(self, y: np.ndarray, batch_size: int) -> np.ndarray:
        labels = np.asarray(y)
        if labels.ndim != 1 or labels.shape[0] != batch_size or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"y must be an integer array of shape ({batch_size},)")
        if np.any(labels < 0) or np.any(labels >= self.layer_sizes[-1]):
            raise ValueError(f"y labels must be in [0, {self.layer_sizes[-1]})")
        return labels.astype(np.int64, copy=False)

    def forward(self, X: np.ndarray, params: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute logits and cache ``A0``, every hidden/output ``Z``, and ``A``."""
        values = self._validate_X(X)
        self._validate_params(params)
        cache: dict[str, np.ndarray] = {"A0": values}
        activation = values
        for layer in range(1, self.num_layers + 1):
            # Each affine map takes (B, n_(l-1)) by (n_(l-1), n_l) to (B, n_l).
            z = activation @ params[f"W{layer}"] + params[f"b{layer}"]
            cache[f"Z{layer}"] = z
            if layer < self.num_layers:
                activation = np.maximum(0.0, z) if self.activation == "relu" else 1.0 / (1.0 + np.exp(-z))
            else:
                # The output layer stays linear: these are raw logits for downstream masking/softmax.
                activation = z
            cache[f"A{layer}"] = activation
        return activation, cache

    def loss(self, logits: np.ndarray, y: np.ndarray, params: dict[str, np.ndarray]) -> float:
        """Mean stable cross-entropy plus optional weight-only L2 regularization."""
        values = np.asarray(logits, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.layer_sizes[-1] or values.shape[0] == 0:
            raise ValueError(f"logits must have shape (B, {self.layer_sizes[-1]}) with B > 0; got {values.shape}")
        labels = self._validate_y(y, values.shape[0])
        self._validate_params(params)
        row_max = np.max(values, axis=1)
        log_partition = row_max + np.log(np.sum(np.exp(values - row_max[:, None]), axis=1))
        data_loss = np.mean(log_partition - values[np.arange(values.shape[0]), labels])
        # The convention is 0.5*l2*sum(W^2); biases are deliberately excluded.
        penalty = 0.5 * self.l2 * sum(float(np.sum(params[f"W{layer}"] ** 2)) for layer in range(1, self.num_layers + 1))
        return float(data_loss + penalty)

    def backward(self, cache: dict[str, np.ndarray], y: np.ndarray,
                 params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Differentiate mean cross-entropy and L2 using cached forward values."""
        self._validate_params(params)
        batch_size = cache["A0"].shape[0]
        labels = self._validate_y(y, batch_size)
        probs = softmax(cache[f"Z{self.num_layers}"])
        # dL/dZ_out = (softmax(logits) - one_hot(y)) / B for mean cross-entropy.
        delta = probs.copy()
        delta[np.arange(batch_size), labels] -= 1.0
        delta /= batch_size
        grads: dict[str, np.ndarray] = {}
        for layer in range(self.num_layers, 0, -1):
            # dW_l = A_(l-1)^T @ dZ_l; shapes are (n_(l-1), B) @ (B, n_l).
            grads[f"W{layer}"] = cache[f"A{layer - 1}"].T @ delta
            # Add derivative l2*W_l of the weight-only 0.5*l2*sum(W_l^2) penalty.
            grads[f"W{layer}"] += self.l2 * params[f"W{layer}"]
            # db_l = sum_B dZ_l, leaving one gradient per output unit.
            grads[f"b{layer}"] = np.sum(delta, axis=0)
            if layer > 1:
                # dA_(l-1) = dZ_l @ W_l^T, with result shape (B, n_(l-1)).
                d_activation = delta @ params[f"W{layer}"].T
                z_previous = cache[f"Z{layer - 1}"]
                if self.activation == "relu":
                    # ReLU'(z) is 1 for z>0 and 0 otherwise; multiply by chain rule.
                    derivative = (z_previous > 0.0).astype(np.float64)
                else:
                    # Sigmoid'(z) = sigmoid(z)*(1-sigmoid(z)), using cached A.
                    previous_activation = cache[f"A{layer - 1}"]
                    derivative = previous_activation * (1.0 - previous_activation)
                # dZ_(l-1) = dA_(l-1) * activation'(Z_(l-1)) elementwise.
                delta = d_activation * derivative
        # Return the public mapping in the same layer order as init_params.
        return {name: grads[name] for layer in range(1, self.num_layers + 1)
                for name in (f"W{layer}", f"b{layer}")}

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray,
                       params: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
        """Return loss and gradients from one forward pass and one backward pass."""
        logits, cache = self.forward(X, params)
        return self.loss(logits, y, params), self.backward(cache, y, params)

    def predict_proba(self, X: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
        """Return class probabilities with shape ``(B, K)``."""
        logits, _ = self.forward(X, params)
        return softmax(logits)

    def predict(self, X: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
        """Return integer argmax class indices with shape ``(B,)``."""
        return np.argmax(self.predict_proba(X, params), axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray, params: dict[str, np.ndarray]) -> float:
        """Return the fraction of correctly classified samples in ``[0, 1]``."""
        values = self._validate_X(X)
        labels = self._validate_y(y, values.shape[0])
        return float(np.mean(self.predict(values, params) == labels))
