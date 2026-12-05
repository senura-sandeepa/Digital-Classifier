import numpy as np

class Dense:

    def __init__(self, input_size, output_size):

        self.input_size = input_size
        self.output_size = output_size
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2 / input_size)
        self.biases = np.zeros(output_size)

    def forward (self, inputs):

        self.inputs = inputs

        output = self.inputs @ self.weights + self.biases
        return output

    def backward (self, dvalues):

        self.dweights = self.inputs.T @ dvalues
        self.dbiases = np.sum(dvalues, axis=0)

        self.dinputs = dvalues @ self.weights.T

        return self.dinputs

