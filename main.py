import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

import cv2


# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize images
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build the neural network
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),   # Convert 2D image to 1D
    layers.Dense(128, activation='relu'),   # Hidden layer
    layers.Dense(10, activation='softmax')  # Output layer (10 digits)
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
model.fit(x_train, y_train, epochs=5)
model.save("digit_model.h5")
print("Model saved successfully!")

# Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test)

print("Test accuracy:", test_acc)

# Make predictions
predictions = model.predict(x_test)

# Show prediction for first 5 images
for i in range(5):

    predicted_digit = np.argmax(predictions[i])

    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Predicted: {predicted_digit} | Actual: {y_test[i]}")
    plt.show()


# Load the saved model
model = tf.keras.models.load_model("digit_model.h5")

# Read image
img = cv2.imread("digit.png", cv2.IMREAD_GRAYSCALE)

# Resize to 28x28
img = cv2.resize(img, (28,28))

# Invert colors (MNIST uses white digit on black background)
img = 255 - img

# Normalize
img = img / 255.0

# Reshape for model
img = img.reshape(1,28,28)

# Predict
prediction = model.predict(img)

predicted_digit = np.argmax(prediction)

print("Predicted digit:", predicted_digit)

# Show image
plt.imshow(img[0], cmap="gray")
plt.title(f"Predicted: {predicted_digit}")
plt.show()