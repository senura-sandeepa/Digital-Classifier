import numpy as np

from src.model import Model
from src.layers.dense import Dense
from src.activations.functions import ReLU, Softmax
from src.dataset import DigitsDataset

dataset = DigitsDataset()
model = Model()

model.add(Dense(64, 32))
model.add(ReLU())
model.add(Dense(32, 10))
model.add(Softmax())

x = np.random.randn(5, 64)
y = np.array([2, 5, 3, 1, 8])

epochs = 50000

for epoch in range(epochs):

    loss = model.train(x, y)

    if epoch % 10 == 0:
        print(f"Epoch: {epoch}, Loss: {loss:.4f}")