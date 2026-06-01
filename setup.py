"""
Project initialization and setup utilities
"""

import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def setup_project():
    """Create necessary directories and files for project"""
    
    directories = [
        'logs',
        'checkpoints',
        'embeddings',
        'uploads',
        'dataset/train',
        'dataset/validation',
        'dataset/test'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")
    
    logger.info("Project setup complete!")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    setup_project()
