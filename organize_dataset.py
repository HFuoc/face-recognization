"""
Dataset migration and organization utility
Helps organize existing dataset into train/validation/test splits
"""

import os
import sys
from pathlib import Path
import shutil
import random
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def migrate_dataset(source_dir='dataset', 
                   train_ratio=0.7, 
                   val_ratio=0.15, 
                   test_ratio=0.15,
                   seed=42):
    """
    Migrate dataset from flat structure to train/val/test split
    
    Args:
        source_dir: Source directory with person folders
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        seed: Random seed
    """
    random.seed(seed)
    
    source_path = Path(source_dir)
    
    # Get all person directories
    person_dirs = [d for d in source_path.iterdir() 
                   if d.is_dir() and d.name not in ['train', 'validation', 'test']]
    
    if not person_dirs:
        logger.error("No person directories found in source directory")
        return
    
    logger.info(f"Found {len(person_dirs)} persons")
    
    # Create train/val/test directories
    train_dir = source_path / 'train'
    val_dir = source_path / 'validation'
    test_dir = source_path / 'test'
    
    for directory in [train_dir, val_dir, test_dir]:
        directory.mkdir(exist_ok=True)
    
    # Process each person
    for person_dir in tqdm(person_dirs, desc="Migrating dataset"):
        person_name = person_dir.name
        
        # Get all images
        image_files = list(person_dir.glob('*.[jJ][pP][gG]'))
        image_files += list(person_dir.glob('*.[pP][nN][gG]'))
        
        if not image_files:
            logger.warning(f"No images found for {person_name}")
            continue
        
        # Shuffle
        random.shuffle(image_files)
        
        # Calculate split indices
        n_images = len(image_files)
        train_idx = int(n_images * train_ratio)
        val_idx = train_idx + int(n_images * val_ratio)
        
        # Split images
        train_images = image_files[:train_idx]
        val_images = image_files[train_idx:val_idx]
        test_images = image_files[val_idx:]
        
        # Create person subdirectories
        for split_dir in [train_dir, val_dir, test_dir]:
            (split_dir / person_name).mkdir(exist_ok=True)
        
        # Copy images
        for img in train_images:
            dest = train_dir / person_name / img.name
            if not dest.exists():
                shutil.copy2(img, dest)
        
        for img in val_images:
            dest = val_dir / person_name / img.name
            if not dest.exists():
                shutil.copy2(img, dest)
        
        for img in test_images:
            dest = test_dir / person_name / img.name
            if not dest.exists():
                shutil.copy2(img, dest)
        
        logger.info(f"{person_name}: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")
    
    logger.info("Dataset migration complete!")


def verify_dataset(dataset_dir='dataset'):
    """
    Verify dataset structure and print statistics
    
    Args:
        dataset_dir: Path to dataset directory
    """
    dataset_path = Path(dataset_dir)
    
    for split in ['train', 'validation', 'test']:
        split_path = dataset_path / split
        
        if not split_path.exists():
            logger.warning(f"{split} directory not found")
            continue
        
        persons = [d for d in split_path.iterdir() if d.is_dir()]
        total_images = 0
        
        logger.info(f"\n{split.upper()} set:")
        for person_dir in sorted(persons):
            images = list(person_dir.glob('*.[jJ][pP][gG]'))
            images += list(person_dir.glob('*.[pP][nN][gG]'))
            total_images += len(images)
            logger.info(f"  {person_dir.name}: {len(images)} images")
        
        logger.info(f"Total {split}: {total_images} images")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Migrate dataset to train/val/test split')
    parser.add_argument('--source', type=str, default='dataset', help='Source directory')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Training ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15, help='Test ratio')
    parser.add_argument('--verify-only', action='store_true', help='Only verify dataset')
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_dataset(args.source)
    else:
        migrate_dataset(args.source, args.train_ratio, args.val_ratio, args.test_ratio)
        verify_dataset(args.source)
