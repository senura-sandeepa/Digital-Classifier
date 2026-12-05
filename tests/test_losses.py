import numpy as np

from src.activations.functions import Softmax
from src.losses.functions import (
    CategoricalCrossEntropy,
    SoftmaxCategoricalCrossEntropy
)

probabilities = np.array([
    [0.2, 0.5, 0.3],
    [0.6, 0.1, 0.3]
])

y_true = np.array([2, 0])

# Approach 1: Separate backward calculations
cce = CategoricalCrossEntropy()
softmax = Softmax()

cce.backward(probabilities, y_true)
softmax.output = probabilities
softmax.backward(cce.dinputs)

separate_gradients = softmax.dinputs

# Approach 2: Combined backward calculation
combined = SoftmaxCategoricalCrossEntropy()
combined.backward(probabilities, y_true)

combined_gradients = combined.dinputs

print("Separate gradients:")
print(separate_gradients)

print("\nCombined gradients:")
print(combined_gradients)

print("\nAre they equal?")
print(np.allclose(separate_gradients, combined_gradients))