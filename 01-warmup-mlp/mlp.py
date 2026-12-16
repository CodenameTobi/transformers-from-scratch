import numpy as np  # Only allowed import!!!

# ====== Activation functions ======


def sigmoid(z):
    # sigmoid(z) = 1 / (1 + exp(-z))
    return 1 / (1 + np.exp(-z))


def relu(z):
    raise NotImplementedError


def tanh(z):
    raise NotImplementedError


def gelu(z):
    raise NotImplementedError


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


# ============================
list1 = [0.1, -0.2, .3, .45, .01]
list2 = [1, 1, -1, 1, 0.5]
# x = np.arange(1,6)
x = np.array(list1)
w = np.array(list2)
z = sigmoid(np.dot(x, w))

print(z)
