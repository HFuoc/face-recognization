"""
Flask API for Face Recognition
"""

import os
import sys
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import cv2
import torch
import yaml
import logging
from werkzeug.utils import secure_filename
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from api.inference import InferenceEngine
from data_processing.face_detector import FaceDetector
from data_processing.face_alignment import FaceAligner
from data_processing.augmentation import DataAugmenter

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__, static_folder=str(project_root / 'frontend'), static_url_path='/static')
CORS(app)

# Load configuration
CONFIG_PATH = project_root / 'config' / 'config.yaml'
with open(CONFIG_PATH, 'r') as f:
    CONFIG = yaml.safe_load(f)

# Setup uploads
UPLOAD_FOLDER = Path(CONFIG['api']['upload_folder'])
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = CONFIG['api']['max_file_size']

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif'}

# Initialize components
device = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info(f"Using device: {device}")

try:
    best_model_path = project_root / CONFIG['checkpoint']['save_dir'] / 'best_model.pth'
    if best_model_path.exists():
        inference_engine = InferenceEngine(str(best_model_path), CONFIG, device)
        logger.info("Inference engine initialized")
    else:
        inference_engine = None
        logger.warning(f"Model not found at {best_model_path}")
except Exception as e:
    logger.error(f"Failed to initialize inference engine: {e}")
    inference_engine = None

face_detector = FaceDetector(CONFIG['dataset']['min_face_size'])
face_aligner = FaceAligner(CONFIG['dataset']['image_size'])


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/', methods=['GET'])
def index():
    """Serve frontend"""
    return send_from_directory(str(project_root / 'frontend'), 'upload.html')


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': inference_engine is not None
    })


@app.route('/api/recognize', methods=['POST'])
def recognize():
    """
    Recognize face in uploaded image
    
    Returns:
        JSON with recognition results
    """
    if inference_engine is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    try:
        # Read image
        image_data = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image'}), 400
        
        # Detect faces
        detections = face_detector.detect_faces(image)
        
        if not detections:
            return jsonify({
                'success': True,
                'faces': [],
                'message': 'No faces detected'
            })
        
        # Extract and process faces
        results = []
        faces = face_detector.extract_faces(image, detections)
        
        for face_data in faces:
            face_image = face_data['face']
            
            # Preprocess
            preprocessed = face_aligner.preprocess_image(face_image)
            preprocessed = np.expand_dims(preprocessed, 0)
            preprocessed = np.transpose(preprocessed, (0, 3, 1, 2))
            preprocessed = torch.from_numpy(preprocessed).float()
            
            result = inference_engine.infer_single_image(preprocessed)
            result['bbox'] = [int(x) for x in face_data['bbox']]
            result['confidence_detection'] = float(face_data['confidence'])
            results.append(result)
        
        return jsonify({
            'success': True,
            'faces': results
        })
    
    except Exception as e:
        logger.error(f"Error during recognition: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/register', methods=['POST'])
def register_face():
    """
    Register a new person
    
    Requires:
        - person_name: Name of person
        - files: List of face images
    """
    if inference_engine is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    person_name = request.form.get('person_name')
    
    if not person_name:
        return jsonify({'error': 'person_name required'}), 400
    
    if 'files[]' not in request.files:
        return jsonify({'error': 'No files part'}), 400
    
    files = request.files.getlist('files[]')
    
    try:
        embeddings = []
        
        for file in files:
            if not allowed_file(file.filename):
                continue
            
            # Read image
            image_data = np.frombuffer(file.read(), np.uint8)
            image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            
            if image is None:
                continue
            
            # Detect and extract face
            detections = face_detector.detect_faces(image)
            
            if detections:
                faces = face_detector.extract_faces(image, [detections[0]])
                face_image = faces[0]['face']
                
                # Preprocess
                preprocessed = face_aligner.preprocess_image(face_image)
                preprocessed = np.expand_dims(preprocessed, 0)
                preprocessed = np.transpose(preprocessed, (0, 3, 1, 2))
                preprocessed = torch.from_numpy(preprocessed).float()
                
                # Get embedding
                embedding = inference_engine.recognizer.get_embedding(preprocessed)
                embeddings.append(embedding)
        
        if not embeddings:
            return jsonify({'error': 'No valid faces found'}), 400
        
        # Register
        inference_engine.recognizer.register_face(person_name, np.array(embeddings))
        
        return jsonify({
            'success': True,
            'message': f'Registered {person_name} with {len(embeddings)} images'
        })
    
    except Exception as e:
        logger.error(f"Error during registration: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/faces', methods=['GET'])
def get_registered_faces():
    """Get list of registered faces"""
    if inference_engine is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    faces = list(inference_engine.recognizer.face_database.keys())
    return jsonify({
        'success': True,
        'faces': faces,
        'count': len(faces)
    })


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large"""
    return jsonify({'error': 'File too large'}), 413


if __name__ == '__main__':
    host = CONFIG['api']['host']
    port = CONFIG['api']['port']
    debug = CONFIG['api']['debug']
    
    logger.info(f"Starting API server on {host}:{port}")
    app.run(host=host, port=port, debug=debug)
