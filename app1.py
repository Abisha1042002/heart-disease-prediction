import os
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import cv2
from PIL import Image, ImageFilter
import numpy as np
import tensorflow as tf
from heart_retina.VGG_predict import VGG_predict  # assuming VGG model for classification

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'static/images'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max file size 16 MB

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/inputimage', methods=['POST'])
def inputimage():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Process the image (e.g., grayscale, filtering, etc.)
        img = cv2.imread(filepath)
        gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply median filter using PIL
        pil_img = Image.fromarray(gray_image)
        filtered_img = pil_img.filter(ImageFilter.MedianFilter(size=3))
        filtered_img_path = os.path.join(app.config['PROCESSED_FOLDER'], 'filtered.jpg')
        filtered_img.save(filtered_img_path)

        # Perform classification (assuming you have a model for classification)
        classification_result = VGG_predict(filepath)  # Custom classification logic here

        # Define disease categories (based on prediction result)
        disease = {0: "No Heart Disease", 1: "Mild", 2: "Moderate", 3: "Severe"}
        disease_result = disease.get(classification_result, "Unknown")

        # Send back processed data
        return jsonify({
            'classification': disease_result,
            'filtered_image_url': f"/static/images/filtered.jpg"
        })

if __name__ == '__main__':
    app.run(debug=True)
