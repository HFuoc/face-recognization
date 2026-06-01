"""
Main training script
Run this to train the face recognition model
"""

import os
import sys
from pathlib import Path
import yaml
import torch
import logging
import argparse
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.cnn_classifier import create_model
from models.train import Trainer
from data_processing import create_data_loaders
from data_processing.augmentation import DataAugmenter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main(config_path=None, resume_path=None):
    """
    Main training function
    
    Args:
        config_path: Path to configuration file
        resume_path: Path to checkpoint to resume from
    """
    # Create logs directory
    Path('logs').mkdir(exist_ok=True)
    
    # Load configuration
    if config_path is None:
        config_path = 'config/config.yaml'
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info("=" * 80)
    logger.info("FACE RECOGNITION TRAINING")
    logger.info("=" * 80)
    logger.info(f"Configuration file: {config_path}")
    
    # Set device
    device = config['training']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        device = 'cpu'
    logger.info(f"Device: {device}")
    
    # Set seed for reproducibility
    torch.manual_seed(config['training']['seed'])
    if device == 'cuda':
        torch.cuda.manual_seed(config['training']['seed'])
    
    # Create data loaders
    logger.info("\nLoading dataset...")
    try:
        # Create augmenter for training
        augmenter = DataAugmenter(config)
        
        train_loader, val_loader, num_classes = create_data_loaders(config)
        logger.info(f"Number of classes: {num_classes}")
        logger.info(f"Training batches: {len(train_loader)}")
        logger.info(f"Validation batches: {len(val_loader)}")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Make sure dataset is organized in dataset/train/ with subdirectories for each person")
        return
    
    # Create model
    logger.info("\nCreating model...")
    try:
        config['model']['num_classes'] = num_classes
        model = create_model(config, num_classes)
        logger.info(f"Model created: {config['model']['architecture']}")
    except Exception as e:
        logger.error(f"Failed to create model: {e}")
        return
    
    # Create trainer
    logger.info("\nInitializing trainer...")
    trainer = Trainer(model, config, device)
    
    # Resume from checkpoint if provided
    if resume_path:
        logger.info(f"Resuming from checkpoint: {resume_path}")
        trainer.load_checkpoint(resume_path)
    
    # Train
    logger.info("\nStarting training...")
    logger.info(f"Epochs: {config['training']['epochs']}")
    logger.info(f"Batch size: {config['training']['batch_size']}")
    logger.info(f"Learning rate: {config['training']['learning_rate']}")
    logger.info("-" * 80)
    
    try:
        trainer.fit(train_loader, val_loader)
        logger.info("-" * 80)
        logger.info(f"Training complete! Best accuracy: {trainer.best_accuracy:.4f}")
        logger.info(f"Model saved at: {config['checkpoint']['save_dir']}/best_model.pth")
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train face recognition model')
    parser.add_argument('--config', type=str, default=None, help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None, help='Resume training from checkpoint')
    
    args = parser.parse_args()
    
    main(args.config, args.resume)
