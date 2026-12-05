from src.model import Model
from src.layers.dense import Dense
from src.activations.functions import ReLU, Softmax
from src.dataset import DigitsDataset
from src.train import train_model
from src.evaluation import accuracy

dataset = DigitsDataset()
model = Model()

model.add(Dense(64, 32))
model.add(ReLU())
model.add(Dense(32, 10))
model.add(Softmax())

train_model(model, dataset.x_train, dataset.y_train, epochs=100, batch_size=32)

prediction = model.forward(dataset.x_test)
test_accuracy = accuracy(prediction, dataset.y_test)
print(f"Test Accuracy: {test_accuracy:.2f}%")


