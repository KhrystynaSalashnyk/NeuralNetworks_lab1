import numpy as np
import matplotlib.pyplot as plt

# ==============================
# 1. Activation function
# ==============================
def activation(z):
    return np.where(z >= 0, 1, 0)

# ==============================
# 2. Network parameters
# ==============================
n_inputs = 2
n_neurons = 3

np.random.seed(42)

# Initial random initialization (uniform distribution)
W = np.random.uniform(-1, 1, (n_neurons, n_inputs))
B = np.random.uniform(-1, 1, (n_neurons, 1))

print("=== Initial parameters ===")
print("Weights W:\n", W)
print("Biases B:\n", B)

# ==============================
# 3. Test input vectors 
# ==============================
inputs = np.array([
    [-7, -7],
    [-3, 4],
    [0, 0],
    [5, -2],
    [7, 7]
])

print("\n=== Network outputs ===\n")

for x in inputs:
    x = x.reshape(2, 1)
    z = W @ x + B
    y = activation(z)
    print("Input:", x.flatten())
    print("Output:", y.flatten())
    print()


# ==============================
# 5. Xavier initialization
# ==============================
limit = np.sqrt(6 / (n_inputs + n_neurons))
W_xavier = np.random.uniform(-limit, limit, (n_neurons, n_inputs))
B_xavier = np.zeros((n_neurons, 1))

print("=== Xavier initialization ===")
print("Weights W:\n", W_xavier)
print("Biases B:\n", B_xavier)

# ==============================
# 6. He initialization
# ==============================
W_he = np.random.randn(n_neurons, n_inputs) * np.sqrt(2 / n_inputs)
B_he = np.zeros((n_neurons, 1))

print("=== He initialization ===")
print("Weights W:\n", W_he)
print("Biases B:\n", B_he)

