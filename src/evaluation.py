import numpy as np

def accuracy (y_pred, y_true):

    predictions = np.argmax(y_pred, axis=1)

    correct_predictions = np.sum(predictions == y_true)

    # Accuracy = (correct_predictions / total_predictions) * 100

    return correct_predictions / len(y_true) * 100