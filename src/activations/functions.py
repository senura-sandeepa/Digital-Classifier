import numpy as np

class ReLU:

    def forward (self, inputs):

        self.inputs = inputs

        # print(self.inputs)

        output = np.maximum(0, self.inputs)
        return output


    def backward (self, dvalues):

        self.dinputs = dvalues.copy()

        self.dinputs[self.inputs <= 0] = 0

        return self.dinputs


class Softmax:

    def forward (self, inputs):

        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))

        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)

        self.output = probabilities
        return probabilities


    def backward(self, dvalues):

        self.dinputs = np.empty_like(dvalues)

        for index, (probabilities, gradient) in enumerate(zip(self.output, dvalues)):

            # print(index, probabilities, gradient)

            jacobian = np.diag(probabilities) - np.outer(probabilities, probabilities)

            self.dinputs[index] = gradient @ jacobian

        return self.dinputs
