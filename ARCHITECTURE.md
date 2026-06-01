# 🏗️ Face Recognition System - Project Architecture

## Sơ Đồ Kiến Trúc

```
┌─────────────────────────────────────────────────────────────────┐
│                   FACE RECOGNITION SYSTEM                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  [Web Upload]      [Webcam Stream]      [Video File]           │
│       ↓                   ↓                    ↓                 │
│  [Flask API]       [Webcam Module]     [Stream Module]         │
│                                                                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                   DATA PROCESSING                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────┐      │
│  │  Face Detection (MTCNN)                              │      │
│  │  - Detect faces in image                             │      │
│  │  - Return bounding boxes                             │      │
│  └──────────────────────────────────────────────────────┘      │
│                          ↓                                       │
│  ┌──────────────────────────────────────────────────────┐      │
│  │  Face Alignment & Preprocessing                      │      │
│  │  - Align faces based on landmarks                    │      │
│  │  - Resize to 224x224                                 │      │
│  │  - Normalize using ImageNet stats                    │      │
│  └──────────────────────────────────────────────────────┘      │
│                          ↓                                       │
│  ┌──────────────────────────────────────────────────────┐      │
│  │  Data Augmentation (Training only)                   │      │
│  │  - Flip, rotate, brightness adjustment              │      │
│  │  - GaussNoise, GaussBlur                             │      │
│  └──────────────────────────────────────────────────────┘      │
│                                                                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    CNN BACKBONE                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌────────────────────────────────────────────────────┐        │
│  │  ResNet50 / MobileNetV2 / EfficientNet            │        │
│  │  - Feature extraction                              │        │
│  │  - Output: (batch_size, channels, height, width)  │        │
│  └────────────────────────────────────────────────────┘        │
│                          ↓                                       │
│  ┌────────────────────────────────────────────────────┐        │
│  │  Global Average Pooling                            │        │
│  │  - (batch_size, channels) -> (batch_size, C)      │        │
│  └────────────────────────────────────────────────────┘        │
│                                                                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                  EMBEDDING HEAD                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌────────────────────────────────────────────────────┐        │
│  │  FC (C -> 512)                                      │        │
│  │  BatchNorm1d(512)                                   │        │
│  │  ReLU()                                             │        │
│  │  FC (512 -> 128)                                    │        │
│  │  BatchNorm1d(128)                                   │        │
│  └────────────────────────────────────────────────────┘        │
│                                                                  │
│           Output: Face Embedding (128-dim vector)              │
│                                                                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────────┐
│   TRAINING   │ │  INFERENCE   │ │   RECOGNITION    │
└──────────────┘ └──────────────┘ └──────────────────┘
        │                  │                  │
        │                  │      ┌───────────┴───────────┐
        │                  │      │                       │
        ▼                  ▼      ▼                       ▼
┌──────────────┐  ┌──────────────┐  ┌──────────┐  ┌─────────────┐
│ ArcFace Loss │  │  Embeddings  │  │  Compare │  │   Result    │
│    (Margin)  │  │  Generated   │  │  Cosine  │  │  Person ID  │
│              │  │              │  │ Similarity│  │ + Confidence│
└──────────────┘  └──────────────┘  └──────────┘  └─────────────┘
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
        ┌──────────────────┴──────────────────┐
        │                                     │
        ▼                                     ▼
┌────────────────────┐          ┌──────────────────────┐
│  CHECKPOINTS       │          │  FACE DATABASE       │
├────────────────────┤          ├──────────────────────┤
│ best_model.pth     │          │ face_database.pkl    │
│ latest_model.pth   │          │ label_encoder.pkl    │
│ optimizer_state    │          │                      │
│ scheduler_state    │          │ {                    │
└────────────────────┘          │   "John": {...},     │
                                │   "Mary": {...}      │
                                │ }                    │
                                └──────────────────────┘

```

## 📊 Data Flow

### Training Pipeline

```
Dataset (train/)
    ↓
Data Loader (batch processing)
    ↓
Face Detection & Alignment
    ↓
Data Augmentation
    ↓
Preprocessing (normalize)
    ↓
CNN Model Forward Pass
    ↓
Embedding Generation
    ↓
ArcFace Loss Computation
    ↓
Backward Pass (optimize)
    ↓
Model Update
    ↓
Save Checkpoint (if best)
```

### Inference Pipeline

```
User Image Upload
    ↓
Read Image (cv2.imread)
    ↓
Face Detection (MTCNN)
    ↓
Extract Face Region
    ↓
Alignment & Preprocessing
    ↓
Model Forward Pass (no grad)
    ↓
Embedding Generation
    ↓
Compare with Database (cosine similarity)
    ↓
Return Person ID + Confidence
    ↓
Display Result
```

## 🔄 API Workflow

```
┌────────────────────────────────────────┐
│     Client (Web/Mobile/CLI)            │
└────────────────┬───────────────────────┘
                 │ HTTP Request
                 ▼
┌────────────────────────────────────────┐
│     Flask API Server                   │
├────────────────────────────────────────┤
│ /api/recognize (POST)                  │
│ /api/register (POST)                   │
│ /api/faces (GET)                       │
│ /health (GET)                          │
└────────────────┬───────────────────────┘
                 │ Process Request
                 ▼
┌────────────────────────────────────────┐
│     Inference Engine                   │
├────────────────────────────────────────┤
│ - Load model                           │
│ - Detect faces                         │
│ - Generate embeddings                  │
│ - Compare with database                │
└────────────────┬───────────────────────┘
                 │ JSON Response
                 ▼
┌────────────────────────────────────────┐
│     Client receives result             │
└────────────────────────────────────────┘
```

## 🗂️ Module Organization

```
data_processing/
  ├── face_detector.py      : Face Detection (MTCNN)
  ├── face_alignment.py     : Face Alignment & Preprocessing
  ├── augmentation.py       : Data Augmentation
  └── __init__.py           : Dataset Loading Utilities
         │
         ├─ FaceDetector class
         ├─ FaceAligner class
         ├─ DataAugmenter class
         └─ FaceRecognitionDataset (PyTorch Dataset)

models/
  ├── cnn_classifier.py     : Model Architectures
  │   ├─ FaceEmbeddingModel
  │   ├─ FaceClassificationModel
  │   ├─ ArcFaceLoss
  │   └─ create_model()
  │
  ├── train.py              : Training Pipeline
  │   └─ Trainer class
  │       ├─ train_epoch()
  │       ├─ validate()
  │       ├─ fit()
  │       └─ save_checkpoint()
  │
  └── __init__.py

api/
  ├── app.py                : Flask API Server
  │   ├─ /health
  │   ├─ /api/recognize
  │   ├─ /api/register
  │   └─ /api/faces
  │
  ├── inference.py          : Inference Engine
  │   ├─ FaceRecognizer class
  │   └─ InferenceEngine class
  │
  ├── utils.py              : API Utilities
  └── __init__.py

realtime/
  ├── webcam_detection.py   : Real-time Webcam
  │   └─ WebcamRecognition class
  │
  ├── stream_detection.py   : Video Stream Processing
  │   └─ StreamDetection class
  │
  └── __init__.py

frontend/
  ├── upload.html           : Web Interface
  ├── app.js                : Frontend Logic
  └── styles.css            : CSS Styling
```

## 🎯 Configuration Hierarchy

```
config/config.yaml (Main Config)
    ├─ dataset
    │   ├─ paths
    │   ├─ image_size
    │   └─ normalization
    │
    ├─ model
    │   ├─ architecture
    │   ├─ embedding_dim
    │   └─ pretrained
    │
    ├─ training
    │   ├─ batch_size
    │   ├─ epochs
    │   ├─ learning_rate
    │   └─ loss_function
    │
    ├─ augmentation
    │   ├─ random_flip
    │   ├─ random_rotation
    │   └─ ...
    │
    ├─ checkpoint
    │   ├─ save_dir
    │   └─ keep_top_k
    │
    ├─ embeddings
    │   ├─ save_dir
    │   └─ similarity_threshold
    │
    ├─ api
    │   ├─ host
    │   ├─ port
    │   └─ max_file_size
    │
    └─ realtime
        ├─ camera_id
        ├─ fps
        └─ confidence_threshold
```

## 💾 Persistent Storage

```
checkpoints/
  ├─ best_model.pth        : Best model weights + optimizer state
  └─ latest_model.pth      : Latest checkpoint

embeddings/
  ├─ face_database.pkl     : Stored face embeddings (dict)
  │  {
  │    "John Doe": {
  │      "embedding": [n_dim float array],
  │      "num_samples": int
  │    },
  │    ...
  │  }
  │
  └─ label_encoder.pkl     : Scikit-learn LabelEncoder

dataset/
  ├─ train/                : Training images (70%)
  ├─ validation/           : Validation images (15%)
  └─ test/                 : Test images (15%)

logs/
  └─ training_*.log        : Training logs with timestamp
```

## 🔗 Model Dependencies

```
Input Image (3, 224, 224)
    ↓
Backbone (ResNet50/MobileNetV2/EfficientNet)
    ↓ 
Global Average Pooling
    ↓
Dense Layer (in_features -> 512)
    ├─ BatchNorm
    └─ ReLU
    ↓
Dense Layer (512 -> embedding_dim=128)
    ├─ BatchNorm
    └─ No activation (normalized later)
    ↓
L2 Normalization (Optional)
    ↓
Embedding Vector (128,)

(For Training) → Classification Head
    ↓
Dense Layer (128 -> num_classes)
    ↓
ArcFace Loss → Cross Entropy
```

---

**Hiểu rõ kiến trúc này sẽ giúp bạn tùy chỉnh hệ thống theo nhu cầu! 🚀**
