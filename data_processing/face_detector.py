"""
Face Detection module using OpenCV Haar Cascades (MTCNN fallback)
Detects faces in images and returns bounding boxes
"""

import cv2
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Try to use MTCNN if available, otherwise use Haar Cascade
try:
    from mtcnn import MTCNN
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False
    logger.warning("MTCNN not available, using OpenCV Haar Cascade for face detection")


class FaceDetector:
    def __init__(self, min_face_size=50):
        """
        Initialize face detector
        
        Args:
            min_face_size: Minimum face size to detect
        """
        self.min_face_size = min_face_size
        
        if MTCNN_AVAILABLE:
            try:
                self.detector = MTCNN()
                self.use_mtcnn = True
                logger.info("MTCNN Face Detector initialized")
            except Exception as e:
                logger.warning(f"MTCNN initialization failed: {e}, using Haar Cascade")
                self._init_haar_cascade()
                self.use_mtcnn = False
        else:
            self._init_haar_cascade()
            self.use_mtcnn = False
    
    def _init_haar_cascade(self):
        """Initialize OpenCV Haar Cascade classifier"""
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.cascade = cv2.CascadeClassifier(cascade_path)
        logger.info("OpenCV Haar Cascade Face Detector initialized")
    
    def detect_faces(self, image):
        """
        Detect faces in an image
        
        Args:
            image: Input image (numpy array or file path)
            
        Returns:
            List of detected faces with bounding boxes and confidence
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if image is None:
            logger.error("Failed to load image")
            return []
        
        if self.use_mtcnn:
            return self._detect_faces_mtcnn(image)
        else:
            return self._detect_faces_haar(image)
    
    def _detect_faces_mtcnn(self, image):
        """Detect faces using MTCNN"""
        detections = self.detector.detect_faces(image)
        
        # Filter by minimum face size
        valid_detections = []
        for detection in detections:
            bbox = detection['box']
            face_width = bbox[2]
            face_height = bbox[3]
            
            if face_width >= self.min_face_size and face_height >= self.min_face_size:
                valid_detections.append(detection)
        
        return valid_detections
    
    def _detect_faces_haar(self, image):
        """Detect faces using OpenCV Haar Cascade"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect faces
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size)
        )
        
        # Convert to MTCNN-like format for compatibility
        detections = []
        for (x, y, w, h) in faces:
            detection = {
                'box': [x, y, w, h],
                'confidence': 0.95,  # Haar Cascade doesn't provide confidence
                'keypoints': {}  # No keypoints from Haar Cascade
            }
            detections.append(detection)
        
        return detections
    
    def extract_faces(self, image, detections, margin=0.3):
        """
        Extract face regions from image
        
        Args:
            image: Input image
            detections: Face detections from detect_faces
            margin: Margin around face (as fraction of face size)
            
        Returns:
            List of face images and their original coordinates
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        faces = []
        for detection in detections:
            x, y, w, h = detection['box']
            
            # Add margin
            margin_x = int(w * margin)
            margin_y = int(h * margin)
            
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(image.shape[1], x + w + margin_x)
            y2 = min(image.shape[0], y + h + margin_y)
            
            face_region = image[y1:y2, x1:x2]
            faces.append({
                'face': face_region,
                'bbox': [x1, y1, x2, y2],
                'confidence': detection['confidence']
            })
        
        return faces
    
    def draw_faces(self, image, detections, confidence_threshold=0.9):
        """
        Draw bounding boxes on image
        
        Args:
            image: Input image
            detections: Face detections
            confidence_threshold: Only draw detections above this threshold
            
        Returns:
            Image with drawn bounding boxes
        """
        if isinstance(image, str):
            image = cv2.imread(image)
        
        image = image.copy()
        for detection in detections:
            if detection['confidence'] < confidence_threshold:
                continue
            
            x, y, w, h = detection['box']
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, f"{detection['confidence']:.2f}", 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.9, (0, 255, 0), 2)
        
        return image
