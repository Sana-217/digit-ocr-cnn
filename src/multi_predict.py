import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = tf.keras.models.load_model("models/digit_model.h5")

# Read image
img = cv2.imread("digits.png", cv2.IMREAD_GRAYSCALE)

# Threshold
_, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

digits = []

# Process each contour
for c in contours:

    x, y, w, h = cv2.boundingRect(c)

    # Ignore tiny noise
    if w < 10 or h < 10:
        continue
    cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)

    digit = thresh[y:y+h, x:x+w]

    # Resize to 20x20
    # maintain aspect ratio
    h, w = digit.shape

    if h > w:
        new_h = 20
        new_w = int(w * (20/h))
    else:
        new_w = 20
        new_h = int(h * (20/w))

    digit = cv2.resize(digit, (new_w, new_h))

    canvas = np.zeros((28,28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit

    digit = canvas / 255.0
    digit = digit.reshape(1,28,28)

    prediction = model.predict(digit)
    predicted_digit = np.argmax(prediction)

    digits.append((x, predicted_digit, w, h))

# Sort digits left → right
digits = sorted(digits, key=lambda x: x[0])
result = "".join(str(d[1]) for d in digits)

print("Detected digits:", result)

plt.imshow(img, cmap="gray")
plt.title(f"Detected: {result}")
plt.show()