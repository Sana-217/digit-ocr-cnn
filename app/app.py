from flask import Flask, render_template, request
import tensorflow as tf
import cv2
import numpy as np

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("models/digit_model.h5")


def predict_digits(image_path):

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.erode(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digits = []

    for c in contours:

        x, y, w, h = cv2.boundingRect(c)

        if w < 10 or h < 10:
            continue

        digit = thresh[y:y+h, x:x+w]

        h1, w1 = digit.shape

        if h1 > w1:
            new_h = 20
            new_w = int(w1 * (20 / h1))
        else:
            new_w = 20
            new_h = int(h1 * (20 / w1))

        digit = cv2.resize(digit, (new_w, new_h))

        canvas = np.zeros((28,28), dtype=np.uint8)

        x_offset = (28 - new_w) // 2
        y_offset = (28 - new_h) // 2

        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit

        digit = canvas / 255.0
        digit = digit.reshape(1,28,28)

        prediction = model.predict(digit)
        predicted_digit = np.argmax(prediction)

        digits.append((x, predicted_digit))

        # draw rectangle
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

        # draw predicted number
        cv2.putText(
            img,
            str(predicted_digit),
            (x, y-5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

    digits = sorted(digits, key=lambda x: x[0])

    result = "".join(str(d[1]) for d in digits)

    # save output image
    output_path = "app/static/output.png"
    cv2.imwrite(output_path, img)

    return result


@app.route("/", methods=["GET","POST"])
def home():

    result = ""

    if request.method == "POST":

        file = request.files["image"]

        path = "upload.png"
        file.save(path)

        result = predict_digits(path)

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)