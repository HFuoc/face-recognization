"""
Real-time Face Recognition from Video Stream
Processes video files and performs face recognition
"""

import cv2
import torch
import numpy as np
import sys
from pathlib import Path
import yaml
import logging
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from api.inference import InferenceEngine
from data_processing.face_detector import FaceDetector
from data_processing.face_alignment import FaceAligner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StreamDetection:
    """
    Face recognition for video streams
    """
    
    def __init__(self, config_path=None):
        """
        Initialize stream detection
        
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
                raise FileNotFoundError(f"Model not found at {best_model_path}")
        except Exception as e:
            logger.error(f"Failed to initialize inference engine: {e}")
            raise
        
        self.face_detector = FaceDetector(self.config['dataset']['min_face_size'])
        self.face_aligner = FaceAligner(self.config['dataset']['image_size'])
    
    def process_video(self, video_path, output_path=None, skip_frames=1):
        """
        Process video file with face recognition
        
        Args:
            video_path: Path to video file
            output_path: Path to save output video (optional)
            skip_frames: Process every Nth frame (for speed)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Setup video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        results_list = []
        
        try:
            pbar = tqdm(total=total_frames, desc="Processing video")
            
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                frame_count += 1
                pbar.update(1)
                
                # Skip frames for speed
                if frame_count % skip_frames != 0:
                    if writer:
                        writer.write(frame)
                    continue
                
                # Detect faces
                detections = self.face_detector.detect_faces(frame)
                
                frame_results = []
                
                # Process each detected face
                if detections:
                    faces = self.face_detector.extract_faces(frame, detections, margin=0.3)
                    
                    for face_data in faces:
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
                        
                        if result['person_name']:
                            color = (0, 255, 0)
                            label = f"{result['person_name']} ({result['confidence']:.2f})"
                        else:
                            color = (0, 0, 255)
                            label = f"Unknown ({result['confidence']:.2f})"
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(frame, (x1, y1 - 30), (x1 + label_size[0] + 10, y1), color, -1)
                        cv2.putText(frame, label, (x1 + 5, y1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        
                        frame_results.append({
                            'frame': frame_count,
                            'person': result['person_name'],
                            'confidence': result['confidence'],
                            'bbox': bbox
                        })
                
                results_list.extend(frame_results)
                
                if writer:
                    writer.write(frame)
            
            pbar.close()
            
            if writer:
                writer.release()
                logger.info(f"Output video saved: {output_path}")
            
            logger.info(f"Processing complete. Detected {len(results_list)} faces")
            
            return results_list
        
        except Exception as e:
            logger.error(f"Error processing video: {e}")
            return None
        
        finally:
            cap.release()
            if writer:
                writer.release()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Process video stream with face recognition')
    parser.add_argument('video', type=str, help='Path to video file')
    parser.add_argument('--output', type=str, default=None, help='Path to save output video')
    parser.add_argument('--skip-frames', type=int, default=1, help='Process every Nth frame')
    parser.add_argument('--config', type=str, default=None, help='Path to configuration file')
    
    args = parser.parse_args()
    
    try:
        detector = StreamDetection(args.config)
        detector.process_video(args.video, args.output, args.skip_frames)
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)
