"""
Training script for Face Recognition Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import logging
from pathlib import Path
from tqdm import tqdm
import numpy as np

logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer class for face recognition model
    """
    
    def __init__(self, model, config, device='cuda'):
        """
        Args:
            model: PyTorch model
            config: Configuration dictionary
            device: Device to use (cuda/cpu)
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.best_accuracy = 0
        self.patience_counter = 0
        
        self.setup_training()
    
    def setup_training(self):
        """Setup optimizer, scheduler, and loss function"""
        training_config = self.config.get('training', {})
        
        # Optimizer
        optimizer_name = training_config.get('optimizer', 'adam').lower()
        lr = float(training_config.get('learning_rate', 0.001))
        weight_decay = float(training_config.get('weight_decay', 1e-4))
        
        if optimizer_name == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        else:
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        # Scheduler
        scheduler_name = training_config.get('scheduler', 'cosine').lower()
        epochs = int(training_config.get('epochs', 100))
        
        if scheduler_name == 'cosine':
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
        elif scheduler_name == 'step':
            self.scheduler = StepLR(self.optimizer, step_size=10, gamma=0.1)
        else:
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Optimizer: {optimizer_name}, Learning rate: {lr}")
        logger.info(f"Scheduler: {scheduler_name}, Epochs: {epochs}")
    
    def train_epoch(self, train_loader):
        """
        Train for one epoch
        
        Args:
            train_loader: Training dataloader
            
        Returns:
            Average loss
        """
        self.model.train()
        total_loss = 0
        
        with tqdm(train_loader, desc='Training') as pbar:
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                embeddings, logits = self.model(images)
                loss = self.criterion(logits, labels)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def validate(self, val_loader):
        """
        Validate model
        
        Args:
            val_loader: Validation dataloader
            
        Returns:
            Validation accuracy and loss
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            with tqdm(val_loader, desc='Validating') as pbar:
                for images, labels in pbar:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    embeddings, logits = self.model(images)
                    loss = self.criterion(logits, labels)
                    
                    total_loss += loss.item()
                    
                    _, predicted = torch.max(logits.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    
                    pbar.set_postfix({'acc': correct/total})
        
        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total
        
        return accuracy, avg_loss
    
    def save_checkpoint(self, path, is_best=False):
        """Save model checkpoint"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_accuracy': self.best_accuracy
        }, path)
        
        logger.info(f"Checkpoint saved: {path}")
        
        if is_best:
            logger.info(f"Best model saved!")
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_accuracy = checkpoint.get('best_accuracy', 0)
        
        logger.info(f"Checkpoint loaded: {path}")
    
    def fit(self, train_loader, val_loader):
        """
        Train model for multiple epochs
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
        """
        training_config = self.config.get('training', {})
        epochs = training_config.get('epochs', 100)
        early_stopping_patience = training_config.get('early_stopping_patience', 10)
        
        for epoch in range(epochs):
            logger.info(f"\nEpoch {epoch+1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_accuracy, val_loss = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step()
            
            logger.info(f"Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}, Val acc: {val_accuracy:.4f}")
            
            # Save best model
            if val_accuracy > self.best_accuracy:
                self.best_accuracy = val_accuracy
                self.patience_counter = 0
                self.save_checkpoint(
                    self.config['checkpoint']['save_dir'] + '/best_model.pth',
                    is_best=True
                )
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
