# NumPy MLP: Mathematical Model and Interface

## Public API

| Public item | Signature | Inputs | Outputs and shapes |
|---|---|---|---|
| `MLP` | `MLP(layer_sizes, activation="relu", l2=0.0)` | Positive widths `[n_0,...,n_L]` with at least one hidden layer; hidden activation; nonnegative L2 coefficient | Configured model; `n_0` is the caller-provided feature count and `n_L=K` classes |
| `MLP.init_params` | `init_params(seed) -> params` | Optional integer seed | Fresh float64 dictionary with `W_l: (n_(l-1),n_l)` and `b_l: (n_l,)` |
| `copy_params` | `copy_params(params) -> params` | Parameter dictionary | Independent deep-copied arrays with matching keys and shapes |
| `softmax` | `softmax(logits) -> probabilities` | `(B,K)` logits | `(B,K)` row-normalized class probabilities |
| `MLP.forward` | `forward(X, params) -> (logits, cache)` | `X: (B,n_0)`, parameters | Logits `(B,K)` and cache containing `A0`, `Z_l`, `A_l` |
| `MLP.loss` | `loss(logits, y, params) -> float` | Logits `(B,K)`, integer labels `(B,)`, parameters | Mean cross-entropy plus optional weight-only L2 penalty |
| `MLP.backward` | `backward(cache, y, params) -> grads` | Forward cache, labels `(B,)`, current parameters | Gradient dictionary with exactly parameter keys and shapes |
| `MLP.loss_and_grads` | `loss_and_grads(X, y, params) -> (loss, grads)` | Features `(B,n_0)`, labels `(B,)`, parameters | Scalar loss and gradients; runs one forward and one backward pass |
| `MLP.predict_proba` | `predict_proba(X, params) -> probabilities` | Features `(B,n_0)`, parameters | Probabilities `(B,K)` |
| `MLP.predict` | `predict(X, params) -> classes` | Features `(B,n_0)`, parameters | Argmax integer class indices `(B,)` |
| `MLP.accuracy` | `accuracy(X, y, params) -> float` | Features `(B,n_0)`, integer labels `(B,)`, parameters | Correct fraction in `[0,1]` |

Layers are numbered from 1. In the routing task, `K=8` and the later feature vector has dimension 34; the implementation receives that dimension as `layer_sizes[0]` and does not hard-code it. The MLP returns raw logits. Candidate validity is represented in input features, and rollout applies any required logit mask.

## Notation and concrete dimensions

Let a batch have `B` examples, input width `n_0`, output width `n_L=K`, and `L` affine layers. For the intended example `[34,64,64,8]`, `L=3`, `B` remains arbitrary, and `y` has shape `(B,)`. The dimensions at each layer are:

| Quantity | Layer 1 | Layer 2 | Layer 3 |
|---|---:|---:|---:|
| `W_l` | `(34,64)` | `(64,64)` | `(64,8)` |
| `b_l` | `(64,)` | `(64,)` | `(8,)` |
| `Z_l`, `A_l` | `(B,64)` | `(B,64)` | `(B,8)` |
| `dW_l` | `(34,64)` | `(64,64)` | `(64,8)` |
| `db_l` | `(64,)` | `(64,)` | `(8,)` |
| `dZ_l`, `dA_l` | `(B,64)` | `(B,64)` | `(B,8)` |

The input activation is `A_0=X`, shape `(B,34)`. In backpropagation, `dA_0` would have shape `(B,34)` but is not needed to update parameters.

## Forward pass

For each layer `l=1,...,L`, an affine transform computes

\[
Z_l=A_{l-1}W_l+b_l,
\]

where `A_(l-1)` is `(B,n_(l-1))`, `W_l` is `(n_(l-1),n_l)`, and broadcasting `b_l` with shape `(n_l,)` yields `Z_l` of shape `(B,n_l)`. For hidden layers, `A_l=\phi(Z_l)` has shape `(B,n_l)`. At the output, `A_L=Z_L` is the raw logits matrix `(B,K)`; output softmax is used to form probabilities, not built into the forward logits.

The hidden activation is configurable:

\[
\operatorname{ReLU}(z)=\max(0,z),\qquad
\operatorname{ReLU}'(z)=\begin{cases}1&z>0\\0&z\leq0\end{cases}
\]

and

\[
\sigma(z)=\frac{1}{1+e^{-z}},\qquad
\sigma'(z)=\sigma(z)(1-\sigma(z)).
\]

The sigmoid derivative reuses the cached hidden activation. The chosen ReLU derivative at zero is zero.

## Stable probabilities and loss

For logits row `z_i`, softmax subtracts the largest logit before exponentiating:

\[
p_{ik}=\frac{\exp(z_{ik}-m_i)}{\sum_{j=1}^K\exp(z_{ij}-m_i)},\qquad
m_i=\max_j z_{ij}.
\]

Subtracting the same constant from every class leaves softmax unchanged and keeps exponentials in a numerically safe range. Cross-entropy is evaluated with log-sum-exp rather than taking `log(softmax)`:

\[
\mathcal{L}_{CE}=\frac{1}{B}\sum_{i=1}^{B}
\left(m_i+\log\sum_{k=1}^{K}e^{z_{ik}-m_i}-z_{i,y_i}\right).
\]

The optional regularizer uses this explicit convention:

\[
\mathcal{L}=\mathcal{L}_{CE}+\frac{\lambda}{2}\sum_{l=1}^{L}\|W_l\|_F^2.
\]

Biases are excluded. Therefore its derivative adds `lambda*W_l` to each weight gradient and adds nothing to bias gradients. The default `lambda` is zero.

## Backward pass and chain rule

For a one-hot target vector `q_i` with a 1 at class `y_i`, differentiating the mean cross-entropy with respect to the logits gives

\[
\frac{\partial\mathcal{L}}{\partial Z_L}
=\Delta_L=\frac{P-Q}{B},\qquad \Delta_L\in\mathbb{R}^{B\times K}.
\]

For any affine layer, the entrywise equation is

\[
Z_{l,ij}=\sum_{r=1}^{n_{l-1}} A_{l-1,ir}W_{l,rj}+b_{l,j}.
\]

Thus `partial Z_(l,ij) / partial W_(l,rj) = A_(l-1,ir)`. Summing each example's contribution to the scalar loss produces

\[
\frac{\partial\mathcal{L}}{\partial W_l}
=A_{l-1}^{\mathsf T}\Delta_l+\lambda W_l,
\]

with shapes `(n_(l-1),B) @ (B,n_l) = (n_(l-1),n_l)`, matching `W_l`. The bias derivative sums over examples:

\[
\frac{\partial\mathcal{L}}{\partial b_l}
=\sum_{i=1}^{B}\Delta_{l,i:},
\]

which has shape `(n_l,)`. To continue the chain rule to a preceding hidden layer, first differentiate through the affine transform and then the activation elementwise:

\[
G_{l-1}=\Delta_l W_l^{\mathsf T}
\quad (B,n_l)@(n_l,n_{l-1})=(B,n_{l-1}),
\]

\[
\Delta_{l-1}=G_{l-1}\odot\phi'(Z_{l-1})
\quad (B,n_{l-1})\odot(B,n_{l-1})=(B,n_{l-1}).
\]

These equations repeat from layer `L` down to 1. At every step, `dW_l` and `db_l` retain the parameter shapes. In the concrete network, the backward shapes are:

| Operation | Layer 3 | Layer 2 | Layer 1 |
|---|---:|---:|---:|
| `dZ_l` | `(B,8)` | `(B,64)` | `(B,64)` |
| `A_(l-1)^T @ dZ_l` | `(34,B)@(B,8)=(34,8)` | `(64,B)@(B,64)=(64,64)` | `(64,B)@(B,64)=(64,64)` |
| `sum(dZ_l, axis=0)` | `(8,)` | `(64,)` | `(64,)` |
| `dZ_l @ W_l.T` to previous activation | `(B,8)@(8,64)=(B,64)` | `(B,64)@(64,64)=(B,64)` | `(B,64)@(64,34)=(B,34)` (input derivative unused) |

The output has no hidden activation derivative because it is linear. Since optimizers mutate arrays in the supplied `params` dictionary in place, every forward and backward call reads current weights from that dictionary; the model does not retain a stale copy.

## Initialization

Each weight matrix is sampled independently from a zero-mean normal distribution, and biases start at zero. For ReLU hidden layers the implementation uses He scale

\[
W_{l,ij}\sim\mathcal{N}\left(0,\frac{2}{n_{l-1}}\right),
\]

so the standard deviation is `sqrt(2/fan_in)`. The factor of two compensates for the approximate half of activations suppressed by ReLU and helps preserve activation scale through depth. For sigmoid hidden layers it uses Xavier/Glorot normal scale

\[
W_{l,ij}\sim\mathcal{N}\left(0,\frac{2}{n_{l-1}+n_l}\right),
\]

whose standard deviation is `sqrt(2/(fan_in+fan_out))`; balancing fan-in and fan-out helps avoid rapid shrinkage or growth in signals for a saturating activation. The selected hidden activation controls the initialization for all layers, including the final linear layer. A local `default_rng(seed)` makes initialization repeatable without changing NumPy's global random state.
