import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
import logging

# Setup paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from api.inference import InferenceEngine
from data_processing.face_detector import FaceDetector
from data_processing.face_alignment import FaceAligner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Initialize engine
    best_model_path = project_root / config['checkpoint']['save_dir'] / 'best_model.pth'
    if not best_model_path.exists():
        logger.error(f"Model not found at {best_model_path}")
        return
        
    engine = InferenceEngine(str(best_model_path), config, device)
    face_detector = FaceDetector(config['dataset']['min_face_size'])
    face_aligner = FaceAligner(config['dataset']['image_size'])
    
    train_dir = Path(config['dataset']['train_path'])
    if not train_dir.exists():
        logger.error(f"Train directory not found: {train_dir}")
        return
        
    # Lặp qua từng người trong tập train
    for person_dir in train_dir.iterdir():
        if not person_dir.is_dir():
            continue
            
        person_name = person_dir.name
        logger.info(f"Processing person: {person_name}")
        
        embeddings = []
        image_count = 0
        
        # Lấy tối đa 5 ảnh đại diện cho mỗi người để đăng ký
        for img_path in person_dir.glob("*.*"):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
                
            image = cv2.imread(str(img_path))
            if image is None:
                continue
                
            detections = face_detector.detect_faces(image)
            if detections:
                faces = face_detector.extract_faces(image, [detections[0]])
                face_image = faces[0]['face']
                
                preprocessed = face_aligner.preprocess_image(face_image)
                preprocessed = np.expand_dims(preprocessed, 0)
                preprocessed = np.transpose(preprocessed, (0, 3, 1, 2))
                preprocessed = torch.from_numpy(preprocessed).float()
                
                embedding = engine.recognizer.get_embedding(preprocessed)
                embeddings.append(embedding)
                
                image_count += 1
                if image_count >= 5:  # Chỉ cần 5 ảnh là đủ tốt để lấy trung bình vector
                    break
                    
        if embeddings:
            engine.recognizer.register_face(person_name, np.array(embeddings))
            logger.info(f"-> Successfully registered {person_name} with {len(embeddings)} images")
        else:
            logger.warning(f"-> Could not detect any valid faces for {person_name}")

if __name__ == "__main__":
    main()
