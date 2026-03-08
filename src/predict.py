import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model("models/digit_model.h5")

# Read image
img = cv2.imread("digit.png", cv2.IMREAD_GRAYSCALE)

# Convert to binary
_, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# Thicken the digit (important)
kernel = np.ones((5,5), np.uint8)
thresh = cv2.dilate(thresh, kernel, iterations=1)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Take largest contour
c = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(c)

# Crop digit
digit = thresh[y:y+h, x:x+w]

# Create square canvas
size = max(w, h)
canvas = np.zeros((size, size), dtype=np.uint8)

# Center digit
x_offset = (size - w) // 2
y_offset = (size - h) // 2
canvas[y_offset:y_offset+h, x_offset:x_offset+w] = digit

# Resize to MNIST size
# Resize to 20x20 first
digit = cv2.resize(canvas, (20, 20))

# Create blank 28x28 image
final_img = np.zeros((28, 28), dtype=np.uint8)

# Place digit in center
final_img[4:24, 4:24] = digit

digit = final_img

# Normalize
digit = digit / 255.0

# Reshape for model
digit_input = digit.reshape(1, 28, 28)

# Predict
prediction = model.predict(digit_input)
predicted_digit = np.argmax(prediction)

print("Predicted digit:", predicted_digit)

# Show processed image
plt.imshow(digit, cmap="gray")
plt.title(f"Predicted: {predicted_digit}")
plt.show()