# Prompt 03c

Date: 12/12/2026
Person: Thevidu Bhanuka
Tool: Codex app
Commit: Prompt 03: NumPy MLP with backprop, tests and math doc (AI-generated with Codex)

Open src/mlp.py and read forward() and backward() against docs/mlp_math.md. Tell me what is happening how it is significant.

forward() and backward() match the main equations and dimensions in docs/mlp_math.md.

### What forward() does

It first checks that X has shape (B, n₀) and that every parameter has the expected key and shape. It saves the input as A0, then processes each layer:

z = activation @ params[f"W{layer}"] + params[f"b{layer}"]

For a layer with input width n*(l-1) and output width n_l, that is (B, n*(l-1)) @ (n\_(l-1), n_l) + (n_l,), giving Z_l with shape (B, n_l). Bias broadcasting adds the same bias vector to each batch row.

Hidden layers apply the configured ReLU or sigmoid and cache their activations. The final layer remains linear: its Z is the returned raw logits. This matters because the caller can apply softmax for classification, or mask invalid candidates during routing, without the MLP hiding those logits inside a probability transformation.

### What backward() does

It starts by applying stable softmax to the cached output logits. For each example, it subtracts 1 from the probability of its correct class, then divides by batch size. This implements the documented mean-loss derivative:

dZₒᵤₜ = (P-Q)/B.

It walks backward through the layers. At each one it:

- Computes dW*l = A*(l-1).T @ dZ_l, producing a gradient with the same shape as W_l.
- Adds l2 \* W_l to that weight gradient, matching the documented weight-only regularization term.
- Sums dZ_l over the batch to produce db_l, shape (n_l,).
- For a preceding hidden layer, multiplies by the current weights’ transpose, then by the ReLU or sigmoid derivative elementwise.

It returns gradients in the same forward layer order as the parameter dictionary. That keeps the interface predictable for optimizers, while the computation itself still runs backward.

### Why it is significant

Together, these methods turn a batch of input features into scores and compute how each weight and bias contributed to the loss. That gives the hand-written optimizers the exact gradient arrays they need to update the shared parameter arrays. Caching Z_l and A_l avoids recomputing the forward pass during backpropagation, and using the parameters passed into each call ensures the next call sees in-place optimizer updates.

For the documented [34,64,64,8] example, the output logits and dZ₃ are (B,8); hidden activations and hidden deltas are (B,64); the three weight gradients have shapes (34,64), (64,64), and (64,8); and the bias gradients have shapes (64,), (64,), and (8,). This shape agreement is what lets each optimizer update its corresponding parameter directly.

One detail to keep in mind: the implementation uses the ReLU derivative of zero when Z is exactly zero, as documented. ReLU’s derivative at zero is not unique, so choosing a consistent convention matters for reproducible gradient checks
