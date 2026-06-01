"""
Data Loading and Processing utilities
"""

import os
import logging
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2

logger = logging.getLogger(__name__)


class FaceRecognitionDataset(Dataset):
    """
    Face Recognition Dataset for PyTorch
    Expects directory structure:
    dataset/
        person_name_1/
            img1.jpg
            img2.jpg
        person_name_2/
            img1.jpg
    """
    
    def __init__(self, data_dir, transform=None, target_size=224):
        """
        Args:
            data_dir: Path to dataset directory
            transform: Transformation pipeline
            target_size: Target image size
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.target_size = target_size
        self.images = []
        self.labels = []
        self.label_to_name = {}
        
        self._load_dataset()
    
    def _load_dataset(self):
        """Load dataset from directory"""
        persons = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        
        for label, person_dir in enumerate(persons):
            self.label_to_name[label] = person_dir.name
            
            for img_file in person_dir.glob('*.[jJ][pP][gG]'):
                self.images.append(str(img_file))
                self.labels.append(label)
            
            for img_file in person_dir.glob('*.[pP][nN][gG]'):
                self.images.append(str(img_file))
                self.labels.append(label)
        
        logger.info(f"Loaded {len(self.images)} images from {len(persons)} persons")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Read image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.target_size, self.target_size))
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            # Manual normalization and tensor conversion if no transform
            image = image.astype(np.float32) / 255.0
            # ImageNet normalization
            mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
            image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
            image = (image - mean) / std
            image = torch.from_numpy(image).float()
        
        return image, label
    
    def get_num_classes(self):
        return len(self.label_to_name)
    
    def get_label_name(self, label):
        return self.label_to_name.get(label, "Unknown")


def create_data_loaders(config, transform_train=None, transform_val=None):
    """
    Create training and validation dataloaders
    
    Args:
        config: Configuration dictionary
        transform_train: Training transforms
        transform_val: Validation transforms
        
    Returns:
        train_loader, val_loader, num_classes
    """
    train_dataset = FaceRecognitionDataset(
        config['dataset']['train_path'],
        transform=transform_train,
        target_size=config['dataset']['image_size']
    )
    
    val_dataset = FaceRecognitionDataset(
        config['dataset']['validation_path'],
        transform=transform_val,
        target_size=config['dataset']['image_size']
    )
    
    training_config = config.get('training', {})
    device = training_config.get('device', 'cpu')
    num_workers = int(training_config.get('num_workers', 0))
    pin_memory = bool(training_config.get('pin_memory', False))

    if device != 'cuda' or not torch.cuda.is_available():
        pin_memory = False

    loader_kwargs = {
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }

    if num_workers > 0:
        loader_kwargs['persistent_workers'] = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        **loader_kwargs
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        **loader_kwargs
    )
    
    return train_loader, val_loader, train_dataset.get_num_classes()
