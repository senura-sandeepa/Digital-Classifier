import numpy as np

class CategoricalCrossEntropy:

    def forward (self, y_pred, y_true):

        correct_confidences = y_pred[np.arange(len(y_pred)), y_true]

        correct_confidences = np.clip(correct_confidences,1e-7, 1 - 1e-7)

        sample_losses = -np.log(correct_confidences)

        return np.mean(sample_losses)


    def backward (self, dvalues, y_true):

        samples = len(dvalues)

        self.dinputs = np.zeros_like(dvalues)

        self.dinputs[np.arange(samples), y_true] = -1 / dvalues[np.arange(samples), y_true] / samples

        print(self.dinputs)

        return self.dinputs


class SoftmaxCategoricalCrossEntropy:

    def __init__(self):

        self.loss = CategoricalCrossEntropy()


    def forward(self, probabilities, y_true):

        return self.loss.forward(probabilities, y_true)


    def backward(self, probabilities, y_true):

        samples = len(probabilities)

        self.dinputs = probabilities.copy()

        self.dinputs[np.arange(samples), y_true] -= 1

        self.dinputs /= samples

        return self.dinputs
