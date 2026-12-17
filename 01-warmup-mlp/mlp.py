import numpy as np


def sigmoid(z):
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

def bce(y_pred, y_true):
    return - np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


"""
Logistic Regression
Input:
- data of shape Nxd, N: number of samples, d:features per sample (here 28x28=784)
Approach:
1. initialize with training data
2. derive shapes of W and b from data shape -> initialize W, b with zeroes
3. compute the output for complete data (forward) 
4. compute bce loss (loss)
5. compute gradients (backwards)
6. Update W and b
7. Repeat 3 -> 4 -> 5 -> 6 for m steps ("training" implemented outside of LogisticRegression class)
"""
class LogisticRegression:
    def __init__(self, X, y):
        # 1. training data
        self.X = X # m x 784
        self.y_true = y
        # 2. weight and bias
        self.w = np.zeros(self.X.shape[1]) # 784 x 1
        self.b = 0 # 1
        
        self.z = None # m x 1
        self.pred = None # m x 1
        self.L = None # 1
        
        self.dw = None
        self.db = None
        
    def forward(self):
        self.z = np.dot(self.X, self.w) + self.b # m x 1
        self.pred = sigmoid(self.z)
        return self.pred
    
    def compute_loss(self):
        self.L = bce(self.pred, self.y_true)
        return self.L
    
    def backwards(self):
        diff = self.pred - self.y_true
        m = diff.size
        # dL/dw = 1/m * (y_pred - y_true)^T X
        self.dw = (1/m) * np.dot(diff.T, self.X)
        # dL/db = 1/m * (y_pred - y_true)^T [1, ..., 1]
        self.db = (1/m) * np.dot(diff.T, np.ones(m))
            
    def update(self, lr):
        self.w = self.w - lr * self.dw
        self.b = self.b - lr * self.db
        
        
