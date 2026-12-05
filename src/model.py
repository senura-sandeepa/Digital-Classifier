from src.layers.dense import Dense

from src.losses.functions import SoftmaxCategoricalCrossEntropy
from src.optimizers.sgd import SGD


class Model:

    def __init__(self):

        self.layers = []
        self.loss = SoftmaxCategoricalCrossEntropy()
        self.optimizer = SGD(learning_rate=0.01)

    def add (self, layer):

        self.layers.append(layer)

    def forward (self, input):

        output = input

        for layer in self.layers:
            output = layer.forward(output)

        return output

    def backward (self, dvalues):

        grad = dvalues

        for layer in reversed(self.layers[:-1]):

            grad = layer.backward(grad)

        return grad

    def calculate_loss (self, probabilities, y_true):

        return self.loss.forward(probabilities, y_true)

    def train (self, x, y):

        predictions = self.forward(x)

        mean_loss = self.calculate_loss(predictions, y)

        gradients = self.loss.backward(predictions, y)

        self.backward(gradients)

        for layer in self.layers:

            if (isinstance(layer, Dense)):

                self.optimizer.update_params(layer)

        return mean_loss
