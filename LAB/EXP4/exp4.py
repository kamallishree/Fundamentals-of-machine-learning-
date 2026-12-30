
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Convert output into one-hot encoding
Y = np.eye(3)[y]

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=y
)

# Normalize input data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize network parameters
np.random.seed(42)

input_neurons = 4
hidden_neurons = 8
output_neurons = 3

W1 = np.random.randn(input_neurons, hidden_neurons) * 0.1
b1 = np.zeros((1, hidden_neurons))

W2 = np.random.randn(hidden_neurons, output_neurons) * 0.1
b2 = np.zeros((1, output_neurons))

learning_rate = 0.1
epochs = 5000

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

# Softmax activation function
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

# Training using Backpropagation
for epoch in range(epochs):

    # Forward propagation
    Z1 = np.dot(X_train, W1) + b1
    A1 = sigmoid(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = softmax(Z2)

    # Calculate error
    loss = -np.mean(
        np.sum(Y_train * np.log(A2 + 1e-9), axis=1)
    )

    # Backward propagation
    dZ2 = (A2 - Y_train) / len(X_train)

    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * A1 * (1 - A1)

    dW1 = np.dot(X_train.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    # Update weights and biases
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if (epoch + 1) % 1000 == 0:
        print("Epoch:", epoch + 1, "Loss:", round(loss, 4))

# Testing the neural network
Z1 = np.dot(X_test, W1) + b1
A1 = sigmoid(Z1)

Z2 = np.dot(A1, W2) + b2
A2 = softmax(Z2)

# Predicted classes
predicted = np.argmax(A2, axis=1)
actual = np.argmax(Y_test, axis=1)

# Calculate accuracy
accuracy = np.mean(predicted == actual) * 100

print("\nActual Values:")
print(actual)

print("\nPredicted Values:")
print(predicted)

print("\nAccuracy:", round(accuracy, 2), "%")
