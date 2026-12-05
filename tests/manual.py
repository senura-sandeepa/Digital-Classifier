from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

digits = load_digits()

# Input data: 1797 images, each containing 64 pixel values.
# Pixel values are normalized from 0–16 to 0–1.
x = digits.data / 16.0
y = digits.target # Actual labels

# Select the first 32 images for our batch
# Shape: (32, 64)
# 32 images, each containing 64 input features.
x1 = x[:32]
print(x1.shape)

# -----------------------------
# INPUT LAYER -> HIDDEN LAYER
# -----------------------------

# First-layer weights.
# 64 input features connected to 32 hidden neurons.
# Shape: (64, 32)
w1 = np.random.randn(64, 32) * np.sqrt(2 / 64)
# Biases for the 32 hidden neurons.
# Shape: (32,)
b1 = np.zeros(32)

# Weighted sums BEFORE activation in the hidden layer.
# Shape: (32, 32)
z1 = x1 @ w1 + b1

# Hidden layer outputs AFTER applying ReLU.
# Shape: (32, 32)
# These are the values produced by the 32 hidden neurons.
h = np.maximum(0, z1)

# -----------------------------
# HIDDEN LAYER -> OUTPUT LAYER
# -----------------------------

# Second-layer weights.
# 32 hidden neurons connected to 10 output neurons.
# Shape: (32, 10)
w2 = np.random.randn(32, 10) * np.sqrt(1 / 64)

# Biases for the 10 output neurons.
# Shape: (10,)
b2 = np.zeros(10)

# Output scores (logits), BEFORE Softmax.
# Shape: (32, 10)
# Each image gets 10 scores, one for each digit.
z2 = h @ w2 + b2

# -----------------------------
# SOFTMAX
# -----------------------------

# Numerical stability: subtract the maximum score
# from each image's 10 scores.
z2 = z2 - np.max(z2, axis=1, keepdims=True)

# Exponentiate the output scores.
exp_scores = np.exp(z2)

# Final predicted probabilities.
# Shape: (32, 10)
# Each row contains probabilities for digits 0–9.
# Each row sums to approximately 1.
probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True) # Shape: (32, 10)

# -----------------------------
# CROSS-ENTROPY LOSS
# -----------------------------

total_loss = []
for i in range(len(y[:32])):
    # Correct digit for image i.
    actual_digit = y[i]

    # Probability assigned to the correct digit.
    correct_probability = probabilities[i, actual_digit]

    # Loss for this individual image.
    total_loss.append(-np.log(correct_probability))


# Average loss across all 32 images.
mean_loss = np.sum(total_loss) / len(total_loss)
print(mean_loss)

y_one_hot = np.eye(10)[y[:32]]
# print(probabilities)
print(y_one_hot)


dZ2 = probabilities - y_one_hot
print(dZ2.shape, "lllllllllll")

dW2 = h.T @ dZ2 / 32

db2 = np.sum(dZ2, axis=0) / 32

dh = dZ2 @ w2.T

dZ1 = dh * (z1 > 0)
print("/////////////////////////////")
print(dZ1.shape)

dW1 = x1.T @ dZ1 / 32

# bias_gradient = 0

# for i in range(32):
#
#     bias_gradient += dZ1[i, 0] * 1
#
# bias_gradient /= 32
# print(bias_gradient)

db1 = np.sum(dZ1, axis=0) / 32
print(db1.shape)


# print(dW1.shape)
# print(dW1)
#
# print(db2)

# bias_gradient = 0
#
# for i in range(32):
#
#     bias_gradient += dZ2[i, 0] * 1
#
# bias_gradient = bias_gradient / 32
# print(bias_gradient)


# print("dW2 shape:", dW2.shape)
# print("First weight gradient:", dW2[0, 0])
#
# weight_gradients = 0
#
# for i in range(32):
#     weight_gradients += h[i, 0] * dZ2[i, 0]
#
# weight_gradients = weight_gradients / 32
# print("Average weight gradient:", weight_gradients)
# print("dZ2 shape:", dZ2.shape)
# print("First image gradients:", dZ2[0])
#
# single_weight_gradient = h[0, 0] * dZ2[0, 0]
#
# print("Hidden output:", h[0, 0])
# print("Output gradient:", dZ2[0, 0])
# print("Weight gradient contribution:", single_weight_gradient)






























# print("First image hidden values:")
# print(h[0])
#
# print("\nFirst image output scores:")
# print(z2[0])
#
# print("\nMaximum output scores:")
# print(np.max(z2, axis=1))


# counter = 1
# for i in probabilities:
#     print(i, "\n")



# print(x1.shape)
# print(z1.shape)
# print(h.shape)
# print(z2.shape)

# random_matrix = np.random.randn(64, 32)
#
# print(random_matrix[0, 0])
# print((random_matrix * np.sqrt(2 / 64))[0, 0])
#
#
# print("/////////////////////////////////////////////////////////")
#
#
# actual_digit = y[0]
# correct_probability = probabilities[0, actual_digit]
#
# print("Actual digit:", actual_digit)
# print("Correct probability:", correct_probability)
#
# loss = -np.log(correct_probability)
# print("loss", loss)

# scores = np.array([2.0, 5.0, 1.0])
# scores1 = np.array([2.0, 5.0, 1.0])
#
# exp_scores = np.exp(scores)
# probabilities = exp_scores / np.sum(exp_scores)
#
# print(probabilities)
# print("Total:", np.sum(probabilities))


# A = np.array([
#
#     [1, 2],
#     [3, 4]
#
# ])
#
# B = np.array([
#
#     [5, 6],
#     [7, 8]
#
# ])
#
# c = A @ B
# print(c)
#
# print(c.shape)
#
#
# x = np.random.rand(32, 32)
# w1 = np.random.rand(32, 10)
#
# result = x @ w1
# # print("rsult is :", result)
# print("input :", x.shape)
# print("weight :", w1.shape)
# print("result :", result.shape)
#
# z = np.array([-3, -1, 0, 1, 5])
# relu = np.maximum(0, z)
# print(relu)




# print("Dataset loaded successfully!")
#
# print("Data shape:", digits.data.shape)
# print("Target shape:", digits.target.shape)
# print("Images shape:", digits.images.shape)
#
# print("\nFirst image data:")
# print(digits.data[0])
#
# print("\nFirst image label:")
# print(digits.target[0])
#
# print("\nFirst image:")
# print(digits.images[0])
#
# plt.imshow(digits.images[1700], cmap="gray")
# plt.title(f"Actual digit: {digits.target[1700]}")
# plt.colorbar()
# plt.show()
#
# fig, axes = plt.subplots(2, 5, figsize=(10, 5))
#
# for i, ax in enumerate(axes.flat):
#     ax.imshow(digits.images[i], cmap="gray")
#     ax.set_title(f"Label: {digits.target[i]}")
#     ax.axis("off")
#
# plt.tight_layout()
# plt.show()