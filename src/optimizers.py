"""Hand-written first-order optimizers (NumPy only) for the PUSL2099 coursework.

Shared interface contract
-------------------------
* ``params`` is a ``dict[str, np.ndarray]`` (float64 arrays of any shape).
* ``grads``  is a dict with exactly the same keys and shapes as ``params``.
* ``Optimizer.step(params, grads)`` updates the arrays inside ``params`` IN PLACE
  (``p -= ...``). It never rebinds ``params`` entries and never modifies ``grads``.
* State buffers (velocity, squared-gradient averages, Adam moments) are created
  in ``__init__`` with the same keys/shapes as ``params`` and start at zero.

Public API: Optimizer, SGD, SGDMomentum, RMSprop, AdaGrad, Adam,
OPTIMIZER_NAMES, get_optimizer.

Notation used in the docstrings: theta = a parameter array, g = its gradient,
lr = learning rate, everything is applied element-wise to every array in ``params``.
"""

import numpy as np


# --------------------------------------------------------------------------- #
# Small validation helpers (clear error messages are part of the contract)
# --------------------------------------------------------------------------- #
def _check_positive(name, value):
    """Raise ValueError unless ``value`` is a finite real number > 0."""
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not ok or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")


def _check_unit_interval(name, value):
    """Raise ValueError unless ``value`` is a real number with 0 <= value < 1."""
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not ok or not (0.0 <= value < 1.0):
        raise ValueError(f"{name} must be in the range [0, 1), got {value!r}")


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class Optimizer:
    """Base class: stores the learning rate, validates inputs, owns the state buffers.

    Subclasses implement ``_update(params, grads)`` (the actual update rule).
    ``step`` first validates the inputs, then increments the step counter ``t``,
    then calls ``_update``.

    Class attribute
    ---------------
    NUM_STATE_BUFFERS : int
        Number of extra buffers of size P (P = total number of parameters).
    """

    NUM_STATE_BUFFERS = 0  # overridden by each subclass

    def __init__(self, params, lr, **hyperparams):
        # lr must be a positive finite number
        _check_positive("lr", lr)
        self.lr = float(lr)
        # keep the hyperparameters for printing / logging
        self.hyperparams = dict(hyperparams)
        # remember the keys and shapes we were created with; step() checks against them
        self._keys = list(params.keys())
        self._shapes = {}
        for key in self._keys:
            arr = params[key]
            if not isinstance(arr, np.ndarray) or not np.issubdtype(arr.dtype, np.floating):
                raise ValueError(f"params['{key}'] must be a floating-point numpy array")
            self._shapes[key] = arr.shape
        # list of state buffers; each buffer is a dict with the same keys/shapes as params
        self._buffers = []
        # step counter (only Adam uses it in its maths, but every optimizer counts steps)
        self.t = 0

    # ---- state handling --------------------------------------------------- #
    def _new_buffer(self):
        """Create one zero-initialised buffer (dict with params' keys and shapes)."""
        buf = {key: np.zeros(self._shapes[key]) for key in self._keys}
        self._buffers.append(buf)
        return buf

    @property
    def state_buffers(self):
        """List of the extra state buffers (each is a dict like ``params``)."""
        return self._buffers

    def reset(self):
        """Zero every state buffer and the step counter (acts like a fresh optimizer)."""
        for buf in self._buffers:
            for key in buf:
                buf[key].fill(0.0)  # zero in place so references stay valid
        self.t = 0

    # ---- input checking --------------------------------------------------- #
    def _check_dict(self, what, d):
        """Check that dict ``d`` has the keys and shapes the optimizer was created with."""
        if set(d.keys()) != set(self._keys):
            raise ValueError(
                f"{what} keys {sorted(d.keys())} do not match the optimizer's "
                f"parameter keys {sorted(self._keys)}"
            )
        for key in self._keys:
            if np.shape(d[key]) != self._shapes[key]:
                raise ValueError(
                    f"{what}['{key}'] has shape {np.shape(d[key])} but the optimizer was "
                    f"created with shape {self._shapes[key]}"
                )

    # ---- public step ------------------------------------------------------ #
    def step(self, params, grads):
        """Update ``params`` in place using ``grads``. Returns None."""
        self._check_dict("params", params)  # same keys/shapes as at creation
        self._check_dict("grads", grads)  # grads must match too
        self.t += 1  # one more step taken
        self._update(params, grads)  # the actual rule (in the subclass)

    def _update(self, params, grads):
        raise NotImplementedError("Use a subclass such as SGD, SGDMomentum, RMSprop, AdaGrad or Adam")


# --------------------------------------------------------------------------- #
# 1. Plain SGD
# --------------------------------------------------------------------------- #
class SGD(Optimizer):
    """Stochastic gradient descent (no momentum).

    Update:        theta <- theta - lr * g
    Extra buffers: 0 (NUM_STATE_BUFFERS = 0)
    Defaults:      lr = 0.01
    Intuition:     walk straight downhill, one fixed-size multiple of the slope.
    """

    NUM_STATE_BUFFERS = 0

    def __init__(self, params, lr=0.01):
        super().__init__(params, lr)

    def _update(self, params, grads):
        for key in self._keys:  # loop over every parameter array
            params[key] -= self.lr * grads[key]  # theta <- theta - lr * g  (in place)


# --------------------------------------------------------------------------- #
# 2. SGD with classical momentum
# --------------------------------------------------------------------------- #
class SGDMomentum(Optimizer):
    """SGD with classical momentum (same convention as PyTorch, dampening 0).

    Update:        v <- beta * v + g
                   theta <- theta - lr * v          (v starts at 0)
    Extra buffers: 1 (velocity v)  (NUM_STATE_BUFFERS = 1)
    Defaults:      lr = 0.01, beta = 0.9
    Intuition:     a heavy ball that keeps rolling in directions where gradients
                   agree, which damps zig-zag but can overshoot the minimum.
    """

    NUM_STATE_BUFFERS = 1

    def __init__(self, params, lr=0.01, beta=0.9):
        super().__init__(params, lr, beta=beta)
        _check_unit_interval("beta", beta)
        self.beta = float(beta)
        self.v = self._new_buffer()  # velocity, zeros

    def _update(self, params, grads):
        for key in self._keys:
            g = grads[key]  # current gradient
            self.v[key] = self.beta * self.v[key] + g  # v <- beta*v + g  (decayed history + new gradient)
            params[key] -= self.lr * self.v[key]  # theta <- theta - lr*v  (in place)


# --------------------------------------------------------------------------- #
# 3. RMSprop
# --------------------------------------------------------------------------- #
class RMSprop(Optimizer):
    """RMSprop: divide the gradient by a running RMS of recent gradients.

    Update:        s <- rho * s + (1 - rho) * g^2
                   theta <- theta - lr * g / (sqrt(s) + eps)
    Extra buffers: 1 (squared-gradient average s)  (NUM_STATE_BUFFERS = 1)
    Defaults:      lr = 0.001, rho = 0.9, eps = 1e-8
    Intuition:     every coordinate gets its own step size: large recent gradients
                   shrink the step, small ones enlarge it.
    """

    NUM_STATE_BUFFERS = 1

    def __init__(self, params, lr=0.001, rho=0.9, eps=1e-8):
        super().__init__(params, lr, rho=rho, eps=eps)
        _check_unit_interval("rho", rho)
        _check_positive("eps", eps)
        self.rho = float(rho)
        self.eps = float(eps)
        self.s = self._new_buffer()  # running average of g^2, zeros

    def _update(self, params, grads):
        for key in self._keys:
            g = grads[key]  # current gradient
            # s <- rho*s + (1-rho)*g^2 : exponential moving average of the squared gradient
            self.s[key] = self.rho * self.s[key] + (1 - self.rho) * g * g
            # theta <- theta - lr*g/(sqrt(s)+eps) : per-coordinate scaled step (eps avoids /0)
            params[key] -= self.lr * g / (np.sqrt(self.s[key]) + self.eps)


# --------------------------------------------------------------------------- #
# 4. AdaGrad
# --------------------------------------------------------------------------- #
class AdaGrad(Optimizer):
    """AdaGrad: divide the gradient by the root of ALL past squared gradients.

    Update:        G <- G + g^2
                   theta <- theta - lr * g / (sqrt(G) + eps)
    Extra buffers: 1 (accumulated squared gradient G)  (NUM_STATE_BUFFERS = 1)
    Defaults:      lr = 0.01, eps = 1e-10
    Intuition:     like RMSprop but with no forgetting, so the effective step size
                   only ever shrinks (good for sparse features, can stall late).
    """

    NUM_STATE_BUFFERS = 1

    def __init__(self, params, lr=0.01, eps=1e-10):
        super().__init__(params, lr, eps=eps)
        _check_positive("eps", eps)
        self.eps = float(eps)
        self.G = self._new_buffer()  # sum of g^2 so far, zeros

    def _update(self, params, grads):
        for key in self._keys:
            g = grads[key]  # current gradient
            self.G[key] = self.G[key] + g * g  # G <- G + g^2 : accumulate, never decay
            # theta <- theta - lr*g/(sqrt(G)+eps) : step shrinks as G grows
            params[key] -= self.lr * g / (np.sqrt(self.G[key]) + self.eps)


# --------------------------------------------------------------------------- #
# 5. Adam
# --------------------------------------------------------------------------- #
class Adam(Optimizer):
    """Adam: momentum on the gradient + RMSprop-style scaling + bias correction.

    Update:        t <- t + 1
                   m <- beta1 * m + (1 - beta1) * g
                   v <- beta2 * v + (1 - beta2) * g^2
                   m_hat = m / (1 - beta1^t)
                   v_hat = v / (1 - beta2^t)
                   theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
    Extra buffers: 2 (first moment m, second moment v) plus the scalar counter t
                   (NUM_STATE_BUFFERS = 2)
    Defaults:      lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8
    Intuition:     a smoothed gradient direction (m) divided by a smoothed gradient
                   size (sqrt(v)); bias correction fixes the zero start of m and v.
    """

    NUM_STATE_BUFFERS = 2

    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(params, lr, beta1=beta1, beta2=beta2, eps=eps)
        _check_unit_interval("beta1", beta1)
        _check_unit_interval("beta2", beta2)
        _check_positive("eps", eps)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m = self._new_buffer()  # first moment (mean of g), zeros
        self.v = self._new_buffer()  # second moment (mean of g^2), zeros

    def _update(self, params, grads):
        # self.t was already incremented in step(), so t >= 1 here  (t <- t + 1)
        bias1 = 1 - self.beta1 ** self.t  # scalar, computed once per step
        bias2 = 1 - self.beta2 ** self.t  # scalar, computed once per step
        for key in self._keys:
            g = grads[key]  # current gradient
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g  # m <- beta1*m + (1-beta1)*g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * g * g  # v <- beta2*v + (1-beta2)*g^2
            m_hat = self.m[key] / bias1  # undo the bias towards 0 of m
            v_hat = self.v[key] / bias2  # undo the bias towards 0 of v
            denom = np.sqrt(v_hat) + self.eps  # sqrt(v_hat) + eps
            params[key] -= self.lr * m_hat / denom  # theta <- theta - lr*m_hat/(sqrt(v_hat)+eps)


# --------------------------------------------------------------------------- #
# Lookup used by the training harness
# --------------------------------------------------------------------------- #
OPTIMIZER_NAMES = ["sgd", "momentum", "rmsprop", "adagrad", "adam"]

_OPTIMIZER_CLASSES = {
    "sgd": SGD,
    "momentum": SGDMomentum,
    "rmsprop": RMSprop,
    "adagrad": AdaGrad,
    "adam": Adam,
}


def get_optimizer(name, params, lr, **hyperparams):
    """Return a new optimizer by name, e.g. ``get_optimizer("adam", params, 1e-3)``."""
    if not isinstance(name, str) or name not in _OPTIMIZER_CLASSES:
        raise ValueError(f"Unknown optimizer name {name!r}; valid names are {OPTIMIZER_NAMES}")
    return _OPTIMIZER_CLASSES[name](params, lr, **hyperparams)
