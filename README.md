# Face Recognition System 🧠

A comprehensive face recognition system built with PyTorch CNN, featuring training, inference API, web interface, and real-time webcam detection.

## 🚀 Features

- **CNN-based Face Recognition**: ResNet50, MobileNetV2, and EfficientNet support
- **Face Detection**: MTCNN-based face detection and alignment
- **Flask API**: REST API for image upload and face recognition
- **Web Frontend**: Interactive UI for face recognition and registration
- **Real-time Detection**: Webcam and video stream processing
- **Face Database**: Persistent storage of face embeddings
- **ArcFace Loss**: Advanced loss function for better face discrimination
- **Model Checkpointing**: Save and load best models

## 📁 Project Structure

```
face-recognization/
├── dataset/
│   ├── train/           # Training images organized by person
│   ├── validation/       # Validation images
│   └── test/            # Test images
│
├── data_processing/
│   ├── face_detector.py  # MTCNN face detection
│   ├── face_alignment.py # Face alignment and preprocessing
│   ├── augmentation.py   # Data augmentation pipeline
│   └── __init__.py       # Dataset loading utilities
│
├── models/
│   ├── cnn_classifier.py # CNN architectures and loss functions
│   ├── train.py          # Training pipeline
│   └── __init__.py
│
├── checkpoints/          # Saved model checkpoints
│   ├── best_model.pth    # Best model weights
│   └── latest_model.pth  # Latest model weights
│
├── embeddings/           # Face embeddings database
│   ├── face_database.pkl # Stored face embeddings
│   └── label_encoder.pkl # Label encoder
│
├── api/
│   ├── app.py            # Flask API server
│   ├── inference.py      # Inference engine
│   ├── utils.py          # API utilities
│   └── __init__.py
│
├── frontend/
│   ├── upload.html       # Web interface
│   ├── app.js            # Frontend logic
│   └── styles.css        # Styling
│
├── realtime/
│   ├── webcam_detection.py    # Real-time webcam detection
│   ├── stream_detection.py    # Video stream processing
│   └── __init__.py
│
├── config/
│   └── config.yaml       # Central configuration file
│
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU support, optional)
- pip

### Setup

1. **Clone repository** and navigate to project directory:
```bash
cd d:\AI\face-recognization
```

2. **Create virtual environment**:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies** (choose one method):

**Option A: Automatic Installation (Recommended)**
```bash
python install_dependencies.py
```

**Option B: Manual Installation**
```bash
python -m pip install --upgrade pip

# Choose PyTorch version:
pip install torch torchvision torchaudio

# Or for specific CUDA version:
# CUDA 11.8: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# CPU only: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
pip install -r requirements.txt
```

4. **Organize dataset**:
```
dataset/train/
├── Person_01/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── Person_02/
│   ├── img1.jpg
│   └── ...
└── ...
```

## 🚆 Quick Start

### 1. Training

Prepare your dataset in `dataset/train/` with subdirectories for each person.

```bash
# Edit config/config.yaml if needed, then:
python -c "
from models.train import Trainer
from models.cnn_classifier import create_model
from data_processing import create_data_loaders
from data_processing.augmentation import DataAugmenter
import yaml
import torch

# Load config
with open('config/config.yaml') as f:
    config = yaml.safe_load(f)

# Create data loaders
train_loader, val_loader, num_classes = create_data_loaders(config)

# Create model
config['model']['num_classes'] = num_classes
model = create_model(config, num_classes)

# Train
device = 'cuda' if torch.cuda.is_available() else 'cpu'
trainer = Trainer(model, config, device)
trainer.fit(train_loader, val_loader)
"
```

### 2. Start API Server

```bash
python api/app.py
```

The API will be available at `http://localhost:5000`

- `GET /health` - Health check
- `POST /api/recognize` - Recognize face in image
- `POST /api/register` - Register new person
- `GET /api/faces` - Get registered faces

### 3. Open Web Interface

Open `frontend/upload.html` in your browser or serve it:

```bash
# Using Python
python -m http.server 8000 --directory frontend
```

Then visit: `http://localhost:8000/upload.html`

### 4. Real-time Webcam Detection

```bash
# Real-time webcam
python realtime/webcam_detection.py

# Video file processing
python realtime/stream_detection.py video.mp4 --output output.mp4
```

## 📋 Configuration

Edit `config/config.yaml` to customize:

- **Dataset**: paths, image size, normalization
- **Model**: architecture, embedding dimension, pretrained weights
- **Training**: batch size, epochs, learning rate, loss function
- **API**: host, port, upload folder
- **Real-time**: camera settings, confidence threshold

## 🔧 API Usage Examples

### Recognize Face

```bash
curl -X POST -F "file=@image.jpg" http://localhost:5000/api/recognize
```

Response:
```json
{
  "success": true,
  "faces": [
    {
      "person_name": "John Doe",
      "confidence": 0.95,
      "bbox": [100, 50, 300, 250],
      "confidence_detection": 0.98
    }
  ]
}
```

### Register New Person

```bash
curl -X POST -F "person_name=John Doe" -F "files[]=@img1.jpg" -F "files[]=@img2.jpg" http://localhost:5000/api/register
```

### Get Registered Faces

```bash
curl http://localhost:5000/api/faces
```

## 🎓 Model Architectures

### Supported Backbones
- **ResNet50**: Good balance of accuracy and speed
- **MobileNetV2**: Lightweight, suitable for edge devices
- **EfficientNet B0**: High efficiency

### Loss Functions
- **ArcFace**: Angular margin loss, recommended for face recognition
- **CosFace**: Alternative margin-based loss
- **Triplet**: Distance-based loss
- **Softmax**: Standard cross-entropy

## 📊 Training Tips

1. **Data Organization**: Minimum 10-15 images per person for good results
2. **Data Augmentation**: Enabled by default in config
3. **Learning Rate**: Start with 0.001, adjust if needed
4. **Batch Size**: Increase for more GPU memory available
5. **Early Stopping**: Prevents overfitting
6. **Model Checkpointing**: Best model is automatically saved

## 🎯 Performance Optimization

For deployment:

1. **Convert to ONNX**:
```python
import torch
import onnx

model = torch.load('checkpoints/best_model.pth')
torch.onnx.export(model, dummy_input, 'model.onnx')
```

2. **Use GPU**: Set `device: cuda` in config
3. **Skip Frames**: In video processing for faster inference
4. **Batch Processing**: Process multiple images at once

## 🔐 Security Notes

- Store face embeddings securely
- Validate file uploads on API
- Use HTTPS in production
- Implement authentication for API
- Regular model updates

## 📚 Dependencies

See `requirements.txt` for complete list. Key libraries:

- **PyTorch**: Deep learning framework
- **OpenCV**: Computer vision
- **MTCNN**: Face detection
- **Flask**: Web API
- **scikit-learn**: ML utilities
- **Albumentations**: Data augmentation

## 🐛 Troubleshooting

### No CUDA device
```python
# Force CPU
device = 'cpu'
config['training']['device'] = 'cpu'
```

### Out of memory
- Reduce batch size in config
- Reduce image size
- Use gradient checkpointing

### Poor recognition accuracy
- Add more training data
- Increase training epochs
- Use better lighting conditions
- Increase face margin in config

## 📝 Advanced Usage

### Custom Loss Function

Edit `models/cnn_classifier.py` to add custom loss functions for specific use cases.

### Custom Architecture

```python
from models.cnn_classifier import FaceClassificationModel

class CustomFaceModel(FaceClassificationModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Add custom layers
```

### Batch Processing

```python
from api.inference import InferenceEngine
import numpy as np

engine = InferenceEngine('checkpoints/best_model.pth', config)
batch_images = np.random.randn(32, 3, 224, 224)
results = engine.infer_batch(batch_images)
```

## 📈 Future Enhancements

- [ ] Multi-GPU training
- [ ] Quantization for edge deployment
- [ ] Support for more loss functions
- [ ] Distributed training
- [ ] Online learning capabilities
- [ ] Anonymization features

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please submit pull requests or issues.

## 📞 Support

For issues or questions, please open an issue on the repository.

---

**Happy Face Recognition! 🎉**
