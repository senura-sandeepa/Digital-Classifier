import numpy as np
from src.losses.functions import SoftmaxCategoricalCrossEntropy


from src.model import Model
from src.layers.dense import Dense
from src.activations.functions import ReLU, Softmax

model = Model()

model.add(Dense(64, 32))
model.add(ReLU())
model.add(Dense(32, 10))
model.add(Softmax())

# Generate 5 random samples, each with 64 features
x = np.random.randn(5, 64)

predictions = model.forward(x)

print("Output shape:", predictions.shape)
print("Predictions:")
print(predictions)

print("Probability sums:", np.sum(predictions, axis=1))

y_true = np.array([2, 5, 3, 1, 8])

loss_function = SoftmaxCategoricalCrossEntropy()

loss_function.backward(predictions, y_true)

model.backward(loss_function.dinputs)

print("Backward propagation completed!")
print("Dense 1 weight gradients:", model.layers[0].dweights.shape)
print("Dense 2 weight gradients:", model.layers[2].dweights.shape)

print("////////////////////////////////////////////////////////////")

y_true = np.array([2, 5, 3, 1, 8])

loss = model.calculate_loss(predictions, y_true)

print("Calculated loss:", loss)