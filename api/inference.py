"""
API Inference Module
Handles model inference and face recognition
"""

import torch
import numpy as np
from pathlib import Path
import pickle
import logging
from sklearn.preprocessing import LabelEncoder
from scipy.spatial.distance import cosine

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """
    Face recognition engine for inference
    """
    
    def __init__(self, model, config, device='cuda'):
        """
        Args:
            model: Pre-trained model
            config: Configuration dictionary
            device: Device to use
        """
        self.model = model.to(device)
        self.model.eval()
        self.config = config
        self.device = device
        
        self.face_database = {}
        self.label_encoder = None
        self.load_database()
    
    def load_database(self):
        """Load face database and label encoder"""
        embeddings_dir = Path(self.config['embeddings']['save_dir'])
        db_file = embeddings_dir / self.config['embeddings']['database_file']
        le_file = embeddings_dir / self.config['embeddings']['label_encoder_file']
        
        if db_file.exists():
            with open(db_file, 'rb') as f:
                self.face_database = pickle.load(f)
            logger.info(f"Loaded face database with {len(self.face_database)} persons")
        
        if le_file.exists():
            with open(le_file, 'rb') as f:
                self.label_encoder = pickle.load(f)
            logger.info("Loaded label encoder")
    
    def save_database(self):
        """Save face database and label encoder"""
        embeddings_dir = Path(self.config['embeddings']['save_dir'])
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        
        db_file = embeddings_dir / self.config['embeddings']['database_file']
        le_file = embeddings_dir / self.config['embeddings']['label_encoder_file']
        
        with open(db_file, 'wb') as f:
            pickle.dump(self.face_database, f)
        
        if self.label_encoder:
            with open(le_file, 'wb') as f:
                pickle.dump(self.label_encoder, f)
        
        logger.info("Database saved")
    
    def get_embedding(self, face_image):
        """
        Get face embedding from image
        
        Args:
            face_image: Preprocessed face image tensor (1, 3, H, W)
            
        Returns:
            Face embedding vector
        """
        with torch.no_grad():
            face_image = face_image.to(self.device)
            embedding = self.model.get_embeddings(face_image)
            embedding = embedding.cpu().numpy()
        
        return embedding[0]  # Return single embedding
    
    def register_face(self, person_name, face_embeddings):
        """
        Register a person with their face embeddings
        
        Args:
            person_name: Name of person
            face_embeddings: List of face embeddings for the person
        """
        # Average embeddings for the person
        avg_embedding = np.mean(face_embeddings, axis=0)
        self.face_database[person_name] = {
            'embedding': avg_embedding,
            'num_samples': len(face_embeddings)
        }
        
        logger.info(f"Registered {person_name} with {len(face_embeddings)} samples")
        self.save_database()
    
    def recognize_face(self, face_embedding):
        """
        Recognize a face
        
        Args:
            face_embedding: Face embedding vector
            
        Returns:
            Tuple of (person_name, confidence) or (None, 0)
        """
        if not self.face_database:
            logger.warning("Face database is empty")
            return None, 0
        
        threshold = self.config['embeddings']['similarity_threshold']
        
        best_match = None
        best_similarity = -1
        
        for person_name, data in self.face_database.items():
            stored_embedding = data['embedding']
            
            # Cosine similarity
            similarity = 1 - cosine(face_embedding, stored_embedding)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = person_name
        
        if best_similarity >= threshold:
            return best_match, best_similarity
        else:
            return None, best_similarity
    
    def batch_recognize(self, face_embeddings):
        """
        Recognize multiple faces
        
        Args:
            face_embeddings: Batch of embeddings
            
        Returns:
            List of (person_name, confidence) tuples
        """
        results = []
        for embedding in face_embeddings:
            result = self.recognize_face(embedding)
            results.append(result)
        
        return results


class InferenceEngine:
    """
    Complete inference pipeline
    """
    
    def __init__(self, model_path, config, device='cuda'):
        """
        Args:
            model_path: Path to saved model
            config: Configuration dictionary
            device: Device to use
        """
        self.config = config
        self.device = device
        self.model = self._load_model(model_path)
        self.recognizer = FaceRecognizer(self.model, config, device)
    
    def _load_model(self, model_path):
        """Load model from checkpoint"""
        from models.cnn_classifier import create_model
        
        checkpoint = torch.load(model_path, map_location=self.device)
        model = create_model(self.config)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        model.eval()
        
        logger.info(f"Model loaded from {model_path}")
        return model
    
    def infer_single_image(self, preprocessed_image):
        """
        Inference on single image
        
        Args:
            preprocessed_image: Preprocessed image (1, 3, H, W)
            
        Returns:
            Recognition result
        """
        embedding = self.recognizer.get_embedding(preprocessed_image)
        person_name, confidence = self.recognizer.recognize_face(embedding)
        
        return {
            'person_name': person_name,
            'confidence': float(confidence),
            'embedding': embedding.tolist()
        }
    
    def infer_batch(self, preprocessed_images):
        """
        Inference on batch of images
        
        Args:
            preprocessed_images: Batch of images (N, 3, H, W)
            
        Returns:
            List of recognition results
        """
        results = []
        for i in range(preprocessed_images.shape[0]):
            img = preprocessed_images[i:i+1]
            results.append(self.infer_single_image(img))
        
        return results
