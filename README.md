# Digital Classifier

A handwritten digit classification project built using Python and NumPy.

The project implements a reusable neural network engine from scratch to explore how neural networks work internally, without relying on deep-learning frameworks such as PyTorch or TensorFlow.

## Project Goals

The main goal is to understand the internal mechanisms of neural networks through practical implementation, including forward propagation, backpropagation, gradient descent, and model training.

## Features

- [x] Reusable Dense layers
- [x] ReLU and Softmax activation functions
- [x] Categorical Cross-Entropy loss
- [x] Combined Softmax and Categorical Cross-Entropy implementation
- [x] Stochastic Gradient Descent (SGD) optimizer
- [x] Sequential neural network architecture
- [x] Forward propagation
- [x] Backpropagation
- [x] Mini-batch training
- [x] Training and evaluation pipeline
- [x] Handwritten digit classification using the Scikit-learn Digits dataset

## Model Architecture

The current neural network uses the following architecture:

**64 → 32 → 10**

- Input layer: 64 features
- Hidden layer: 32 neurons with ReLU activation
- Output layer: 10 neurons with Softmax activation

The model classifies handwritten digits from 0 to 9.

## Dataset

The project uses the Digits dataset provided by Scikit-learn.

- Total samples: 1,797
- Image dimensions: 8 × 8 pixels
- Input features: 64
- Number of classes: 10 (digits 0–9)
- Pixel values: Normalized to the range 0–1
- Training/testing split: 80% / 20%
- Stratified train-test splitting

## Results

In one training run, the model achieved:

**Test Accuracy: 95.00%**

The result is based on the held-out test dataset and may vary between training runs due to random weight initialization.

## Technology Stack

- Python
- NumPy
- Scikit-learn

## Project Structure

```text
digital-classifier/
├── data/
├── notebooks/
├── src/
│   ├── activations/
│   ├── layers/
│   ├── losses/
│   ├── optimizers/
│   ├── dataset.py
│   ├── evaluation.py
│   ├── model.py
│   └── train.py
├── tests/
├── main.py
├── test.py
├── README.md
└── requirements.txt
```

## How to Run

Clone the repository:

```bash
git clone <repository-url>
```

Install the required dependencies:

```bash
pip install numpy scikit-learn
```

Run the project:

```bash
python main.py
```

## Learning Objectives

This project is part of my journey into Machine Learning and Neural Networks.

The main learning objectives are:

- Understand how neural networks process input data.
- Implement forward propagation and backpropagation.
- Understand gradients and the chain rule.
- Implement gradient descent and parameter updates.
- Explore mini-batch training.
- Understand loss functions and activation functions.
- Build a neural network without using deep-learning frameworks.

## Project Status

**Core neural network implementation completed.**

Further improvements and experiments are planned, including prediction visualization, confusion matrix analysis, and additional model evaluation.