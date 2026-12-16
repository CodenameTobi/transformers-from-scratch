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


def bce(y_pred, y_true):
    # BCE = - (1/N) * ∑_i=1^N [y_i * log(y_hat_i) + (1 - y_i) * log (1 - y_hat_i)]
    return - np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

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
