"""
Project Health Check
Verify that all components are in place
"""

import os
from pathlib import Path
import sys

def check_structure():
    """Check if project structure is complete"""
    
    required_dirs = [
        'data_processing',
        'models',
        'checkpoints',
        'embeddings',
        'api',
        'frontend',
        'realtime',
        'config',
        'dataset/train',
        'dataset/validation',
        'dataset/test',
    ]
    
    required_files = {
        'config': 'config.yaml',
        'data_processing': ['face_detector.py', 'face_alignment.py', 'augmentation.py', '__init__.py'],
        'models': ['cnn_classifier.py', 'train.py', '__init__.py'],
        'api': ['app.py', 'inference.py', 'utils.py', '__init__.py'],
        'frontend': ['upload.html', 'app.js', 'styles.css'],
        'realtime': ['webcam_detection.py', 'stream_detection.py', '__init__.py'],
        'root': ['train_model.py', 'organize_dataset.py', 'setup.py', 'requirements.txt', 
                 'README.md', 'QUICKSTART.md', 'SETUP_GUIDE.md', 'ARCHITECTURE.md', 'INDEX.md']
    }
    
    print("=" * 60)
    print("🔍 PROJECT HEALTH CHECK")
    print("=" * 60)
    
    # Check directories
    print("\n📁 Checking Directories...")
    all_dirs_ok = True
    for d in required_dirs:
        path = Path(d)
        if path.exists():
            print(f"  ✅ {d}")
        else:
            print(f"  ❌ {d} - MISSING")
            all_dirs_ok = False
    
    # Check files
    print("\n📄 Checking Files...")
    all_files_ok = True
    
    for location, files in required_files.items():
        if location == 'root':
            base_path = Path('.')
        else:
            base_path = Path(location)
        
        if isinstance(files, str):
            files = [files]
        
        for file in files:
            file_path = base_path / file
            if file_path.exists():
                print(f"  ✅ {location}/{file}" if location != 'root' else f"  ✅ {file}")
            else:
                print(f"  ❌ {location}/{file} - MISSING" if location != 'root' else f"  ❌ {file} - MISSING")
                all_files_ok = False
    
    # Check dataset
    print("\n📊 Checking Dataset...")
    dataset_path = Path('dataset')
    if dataset_path.exists():
        for split in ['train', 'validation', 'test']:
            split_path = dataset_path / split
            if split_path.exists():
                persons = [d for d in split_path.iterdir() if d.is_dir()]
                total_images = sum(len(list(p.glob('*.[jJ][pP][gG]')) + list(p.glob('*.[pP][nN][gG]'))) 
                                  for p in persons)
                print(f"  ✅ {split}: {len(persons)} persons, {total_images} images")
            else:
                print(f"  ⚠️  {split}: Empty")
    
    # Summary
    print("\n" + "=" * 60)
    if all_dirs_ok and all_files_ok:
        print("✅ PROJECT STRUCTURE: COMPLETE")
    else:
        print("❌ PROJECT STRUCTURE: INCOMPLETE")
    
    # Python & Dependencies check
    print("\n🐍 Python Environment...")
    print(f"  Python: {sys.version.split()[0]}")
    
    try:
        import torch
        print(f"  ✅ PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  ✅ CUDA: Available ({torch.cuda.get_device_name(0)})")
        else:
            print(f"  ⚠️  CUDA: Not available (will use CPU)")
    except ImportError:
        print(f"  ❌ PyTorch: Not installed")
    
    try:
        import cv2
        print(f"  ✅ OpenCV: {cv2.__version__}")
    except ImportError:
        print(f"  ❌ OpenCV: Not installed")
    
    try:
        import flask
        print(f"  ✅ Flask: {flask.__version__}")
    except ImportError:
        print(f"  ❌ Flask: Not installed")
    
    try:
        import mtcnn
        print(f"  ✅ MTCNN: Available")
    except ImportError:
        print(f"  ❌ MTCNN: Not installed")
    
    print("\n" + "=" * 60)
    print("📋 Next Steps:")
    print("  1. pip install -r requirements.txt")
    print("  2. python organize_dataset.py")
    print("  3. python train_model.py")
    print("  4. python api/app.py (in another terminal)")
    print("  5. Open frontend/upload.html")
    print("=" * 60)


if __name__ == '__main__':
    check_structure()
