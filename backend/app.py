from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from model_utils import ModelWrapper, extract_text_from_image

# Upload folder
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize app
app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model wrapper
model = ModelWrapper(model_path='models/cnn_model.h5')

@app.route('/')
def index():
    return jsonify({'status': 'ok', 'message': 'Fake Prescription Detection API'})

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'no file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'empty filename'}), 400

    # Save uploaded file
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # OCR text extraction
    ocr_text = extract_text_from_image(filepath)

    # Image classification
    prediction, confidence = model.predict_image(filepath)

    return jsonify({
        'ocr_text': ocr_text,
        'prediction': prediction,
        'confidence': float(confidence)
    })

if __name__ == '__main__':
    app.run(debug=True)
