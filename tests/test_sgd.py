import numpy as np
from src.layers.dense import Dense
from src.optimizers.sgd import SGD

layer = Dense(2, 2)

layer.dweights = np.array([
    [0.2, 0.4],
    [0.1, 0.3]
])

layer.dbiases = np.array([0.5, 0.2])

optimizer = SGD(learning_rate=0.1)

old_weights = layer.weights.copy()
old_biases = layer.biases.copy()

optimizer.update_params(layer)

print("Weights updated:", not np.array_equal(old_weights, layer.weights))
print("Biases updated:", not np.array_equal(old_biases, layer.biases))