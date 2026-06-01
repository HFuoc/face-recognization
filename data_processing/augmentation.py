"""
Data Augmentation module
Provides various augmentation techniques for training data
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import logging

logger = logging.getLogger(__name__)


class DataAugmenter:
    def __init__(self, config=None):
        """
        Initialize augmenter with configuration
        
        Args:
            config: Dictionary with augmentation parameters
        """
        self.config = config or {}
        self.setup_augmentation()
    
    def setup_augmentation(self):
        """Setup albumentations pipeline"""
        augmentation_config = self.config.get('augmentation', {})
        
        transforms = []
        
        if augmentation_config.get('random_flip'):
            transforms.append(A.HorizontalFlip(p=augmentation_config['random_flip']))
        
        if augmentation_config.get('random_rotation'):
            transforms.append(A.Rotate(
                limit=augmentation_config['random_rotation'],
                p=0.5
            ))
        
        if augmentation_config.get('random_brightness'):
            transforms.append(A.RandomBrightnessContrast(
                brightness_limit=augmentation_config['random_brightness'],
                contrast_limit=augmentation_config.get('random_contrast', 0.2),
                p=0.5
            ))
        
        if augmentation_config.get('random_blur'):
            transforms.append(A.GaussianBlur(
                blur_limit=3,
                p=augmentation_config['random_blur']
            ))
        
        if augmentation_config.get('gaussian_noise'):
            transforms.append(A.GaussNoise(
                p=augmentation_config['gaussian_noise']
            ))
        
        transforms.append(A.Normalize())
        transforms.append(ToTensorV2())
        
        self.transform = A.Compose(transforms)
        logger.info(f"Augmentation pipeline created with {len(transforms)} transforms")
    
    def augment(self, image):
        """
        Apply augmentation to single image
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Augmented image
        """
        if self.transform:
            augmented = self.transform(image=image)
            return augmented['image']
        return image
    
    def augment_batch(self, images):
        """
        Apply augmentation to batch of images
        
        Args:
            images: List of images
            
        Returns:
            List of augmented images
        """
        return [self.augment(img) for img in images]
    
    def get_static_transforms(self, image_size=224):
        """
        Get static transforms (no randomness) for validation/test
        
        Args:
            image_size: Target image size
            
        Returns:
            Transform function
        """
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(),
        ])
