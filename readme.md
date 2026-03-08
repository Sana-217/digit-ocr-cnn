# Digit OCR using CNN, OpenCV and Flask

Python | TensorFlow | OpenCV | Flask | Computer Vision

A Computer Vision project that detects handwritten digits from an uploaded image using **OpenCV for digit segmentation** and a **Convolutional Neural Network (CNN) trained on the MNIST dataset**.

The application provides a **Flask-based web interface** where users can upload an image containing digits and receive the detected output along with bounding boxes drawn around each digit.

---

## Features

* Handwritten digit recognition
* OpenCV-based digit segmentation
* CNN model trained on MNIST dataset
* Bounding box visualization for detected digits
* Flask web interface for image upload
* Automatic digit ordering (left → right)

---

## Tech Stack

**Languages**

* Python

**Libraries**

* TensorFlow / Keras
* OpenCV
* NumPy
* Flask

**Tools**

* VS Code
* Git & GitHub

---

## Project Structure

Character_Recognition_OCR
│
├── app
│   ├── app.py
│   ├── templates
│   │   └── index.html
│   └── static
│       └── output.png
│
├── models
│   └── digit_model.h5
│
├── src
│   ├── train.py
│   ├── predict.py
│   ├── multi_predict.py
│   ├── preprocess.py
│   └── segment.py
│
├── images
│   ├── digit.png
│   └── digits.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

---

## How It Works

1. User uploads an image through the web interface.
2. Image is converted to grayscale.
3. Binary thresholding is applied.
4. OpenCV detects digit contours.
5. Each digit is segmented and resized to **28×28**.
6. The CNN model predicts the digit.
7. Bounding boxes and predicted digits are drawn on the image.
8. Final result is displayed in the browser.

Pipeline:

Image → Preprocessing → Contour Detection → Digit Segmentation → CNN Prediction → Visualization

---

## Installation

Clone the repository

git clone https://github.com/sana217/digit-ocr-cnn.git

Move into the project folder

cd digit-ocr-cnn

Create a virtual environment

python -m venv venv

Activate the environment (Windows)

venv\Scripts\activate

Install dependencies

pip install -r requirements.txt

Run the application

python app/app.py

Open in browser

http://127.0.0.1:5000

---

## Future Improvements

* Extend recognition to alphabets and symbols
* Improve preprocessing for different handwriting styles
* Support multi-line digit detection
* Add drag-and-drop image upload
* Deploy the web application online

---

## Author

Sana
Computer Science Engineering Student
