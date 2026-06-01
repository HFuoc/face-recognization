"""
Face Alignment and Preprocessing module
Aligns detected faces and prepares them for model input
"""

import cv2
import numpy as np
from scipy.spatial import distance
import logging

logger = logging.getLogger(__name__)


class FaceAligner:
    def __init__(self, target_size=224):
        """
        Initialize face aligner
        
        Args:
            target_size: Target output size for aligned faces
        """
        self.target_size = target_size
    
    def align_face(self, image, landmarks=None):
        """
        Align face based on eye positions
        
        Args:
            image: Face image (already cropped)
            landmarks: Face landmarks from detector (optional)
            
        Returns:
            Aligned face image
        """
        # If no landmarks provided, return resized image
        if landmarks is None:
            return cv2.resize(image, (self.target_size, self.target_size))
        
        # Extract eye landmarks
        left_eye = landmarks['left_eye']
        right_eye = landmarks['right_eye']
        
        # Calculate angle for rotation
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dy, dx))
        
        # Rotate image
        center = (image.shape[1] // 2, image.shape[0] // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        aligned = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))
        
        # Resize to target size
        aligned = cv2.resize(aligned, (self.target_size, self.target_size))
        
        return aligned
    
    def preprocess_image(self, image, normalize=True):
        """
        Preprocess image for model input
        
        Args:
            image: Input image
            normalize: Whether to normalize to ImageNet values
            
        Returns:
            Preprocessed image tensor
        """
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image = cv2.resize(image, (self.target_size, self.target_size))
        
        # Convert to float
        image = image.astype(np.float32)
        
        # Normalize
        if normalize:
            # ImageNet normalization
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image / 255.0
            image = (image - mean) / std
        else:
            image = image / 255.0
        
        return image
    
    def batch_preprocess(self, images, normalize=True):
        """
        Preprocess batch of images
        
        Args:
            images: List of input images
            normalize: Whether to normalize
            
        Returns:
            Batch tensor (N, 3, H, W)
        """
        processed = []
        for image in images:
            processed.append(self.preprocess_image(image, normalize))
        
        # Convert to (N, 3, H, W) format for PyTorch
        batch = np.array(processed)
        batch = np.transpose(batch, (0, 3, 1, 2))
        
        return batch
