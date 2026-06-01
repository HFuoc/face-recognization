"""
Real-time Face Recognition from Webcam
Captures video stream and performs face recognition in real-time
"""

import cv2
import torch
import numpy as np
import sys
from pathlib import Path
import yaml
import logging

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from api.inference import InferenceEngine
from data_processing.face_detector import FaceDetector
from data_processing.face_alignment import FaceAligner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WebcamRecognition:
    """
    Real-time face recognition from webcam
    """
    
    def __init__(self, config_path=None):
        """
        Initialize webcam recognition
        
        Args:
            config_path: Path to configuration file
        """
        if config_path is None:
            config_path = project_root / 'config' / 'config.yaml'
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        try:
            best_model_path = project_root / self.config['checkpoint']['save_dir'] / 'best_model.pth'
            if best_model_path.exists():
                self.inference_engine = InferenceEngine(str(best_model_path), self.config, self.device)
                logger.info("Inference engine initialized")
            else:
                logger.error(f"Model not found at {best_model_path}")
                raise FileNotFoundError(f"Model not found at {best_model_path}")
        except Exception as e:
            logger.error(f"Failed to initialize inference engine: {e}")
            raise
        
        self.face_detector = FaceDetector(self.config['dataset']['min_face_size'])
        self.face_aligner = FaceAligner(self.config['dataset']['image_size'])
    
    def run(self):
        """Run real-time recognition"""
        realtime_config = self.config['realtime']
        
        # Open camera
        cap = cv2.VideoCapture(realtime_config['camera_id'])
        
        if not cap.isOpened():
            logger.error("Failed to open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, realtime_config['frame_width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, realtime_config['frame_height'])
        cap.set(cv2.CAP_PROP_FPS, realtime_config['fps'])
        
        logger.info("Camera opened successfully")
        logger.info("Press 'q' to quit, 's' to save frame")
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    logger.error("Failed to read frame")
                    break
                
                frame_count += 1
                
                # Detect faces
                detections = self.face_detector.detect_faces(frame)
                
                # Process each detected face
                if detections:
                    faces = self.face_detector.extract_faces(frame, detections, margin=0.3)
                    
                    for i, face_data in enumerate(faces):
                        face_image = face_data['face']
                        bbox = face_data['bbox']
                        
                        # Preprocess
                        preprocessed = self.face_aligner.preprocess_image(face_image)
                        preprocessed = np.expand_dims(preprocessed, 0)
                        preprocessed = np.transpose(preprocessed, (0, 3, 1, 2))
                        preprocessed = torch.from_numpy(preprocessed).float()
                        
                        # Recognize
                        result = self.inference_engine.infer_single_image(preprocessed)
                        
                        # Draw on frame
                        x1, y1, x2, y2 = bbox
                        
                        # Draw bounding box
                        if result['person_name']:
                            color = (0, 255, 0)  # Green for known
                            label = f"{result['person_name']} ({result['confidence']:.2f})"
                        else:
                            color = (0, 0, 255)  # Red for unknown
                            label = f"Unknown ({result['confidence']:.2f})"
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        
                        # Put label
                        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(frame, (x1, y1 - 30), (x1 + label_size[0] + 10, y1), color, -1)
                        cv2.putText(frame, label, (x1 + 5, y1 - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Add FPS counter
                if frame_count % 30 == 0:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Display frame
                cv2.imshow('Face Recognition', frame)
                
                # Key handling
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Quitting...")
                    break
                elif key == ord('s'):
                    filename = f"frame_{frame_count}.jpg"
                    cv2.imwrite(filename, frame)
                    logger.info(f"Frame saved: {filename}")
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera released")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time face recognition from webcam')
    parser.add_argument('--config', type=str, default=None, help='Path to configuration file')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    
    args = parser.parse_args()
    
    try:
        recognition = WebcamRecognition(args.config)
        recognition.run()
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)
