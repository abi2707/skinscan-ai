import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from skin_analyzer import extract_face_region, analyze_skin, classify_skin_type, get_recommendation

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json.get('image', '')
    if not data:
        return jsonify({'error': 'No image received'}), 400

    # Decode base64 image from webcam
    header, encoded = data.split(',', 1)
    img_bytes = base64.b64decode(encoded)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    face, bbox = extract_face_region(image)
    if face is None:
        return jsonify({'error': 'No face detected. Please look directly at the camera in good lighting.'}), 400

    metrics  = analyze_skin(face)
    skin_type, concerns = classify_skin_type(metrics)
    routine  = get_recommendation(skin_type)

    return jsonify({
        'skin_type': skin_type,
        'concerns':  concerns,
        'metrics':   {k: round(v, 1) for k, v in metrics.items()},
        'routine':   routine,
    })

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
