from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

class DigitsDataset:

    def __init__(self):

        self.digits = load_digits()

        self.x = self.digits.data / 16.0
        self.y = self.digits.target

        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            self.x,
            self.y,
            test_size=0.2,
            random_state=42,
            stratify=self.y
        )
