import numpy as np  # Only allowed import!!!

# ====== Activation functions ======
def sigmoid(z):
    # sigmoid(z) = 1 / (1 + exp(-z))
    return 1 / (1 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def tanh(z):
    return (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))


def gelu(z):
    # source: https://arxiv.org/pdf/1606.08415v3
    # GELU(x) = xP(X ≤ x) = xΦ(x).
    # Can be approximated by two formulas (see paper)
    # due to simplicity I chose: z * sigmoid(1.702 z)
    return z * sigmoid(1.702 * z)


# ====== Logistic Regression ======


def bce():
    raise NotImplementedError

# gradient descent

# layer interface: forward and backward methods

# Linear Layer with selectable activations


def softmax():
    # output: cross-entropy
    raise NotImplementedError


# LayerNorm

# =========== Optimizers =================
# SGD

# momentum

# Adam

# =========== MNIST training loop ===========
# with batching
