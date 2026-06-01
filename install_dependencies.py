"""
Smart Dependency Installer for Face Recognition System
Helps install dependencies with proper PyTorch version handling
"""

import subprocess
import sys
import os

def run_command(cmd, description=""):
    """Run a command and handle errors"""
    if description:
        print(f"\n📦 {description}...")
    print(f"  → Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"  ✅ Success!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  ❌ Error: {e.stderr}")
        return False

def main():
    """Main installation flow"""
    print("=" * 70)
    print("🚀 FACE RECOGNITION SYSTEM - DEPENDENCY INSTALLER")
    print("=" * 70)
    
    # Check Python version
    print(f"\n🐍 Python version: {sys.version.split()[0]}")
    if sys.version_info < (3, 8):
        print("  ❌ Python 3.8+ required!")
        return False
    print("  ✅ Version OK")
    
    # Update pip
    print("\n1️⃣  Updating pip...")
    if not run_command([sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
                       "Upgrading pip"):
        print("  ⚠️  Pip update failed, continuing anyway...")
    
    # Choose PyTorch installation method
    print("\n2️⃣  Installing PyTorch...")
    print("\n  Choose PyTorch installation method:")
    print("    1. Latest version (recommended)")
    print("    2. CUDA 11.8 (for NVIDIA GPU)")
    print("    3. CPU only")
    print("    4. CUDA 12.1 (for newer GPUs)")
    print("    0. Skip PyTorch (already installed)")
    
    choice = input("\n  Your choice [1-4, 0 to skip]: ").strip()
    
    pytorch_installed = False
    
    if choice == "1":
        print("\n  📥 Installing latest PyTorch...")
        pytorch_installed = run_command(
            [sys.executable, "-m", "pip", "install", 
             "torch", "torchvision", "torchaudio"],
            "Installing PyTorch latest"
        )
    
    elif choice == "2":
        print("\n  📥 Installing PyTorch with CUDA 11.8 support...")
        pytorch_installed = run_command(
            [sys.executable, "-m", "pip", "install", 
             "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cu118"],
            "Installing PyTorch CUDA 11.8"
        )
    
    elif choice == "3":
        print("\n  📥 Installing PyTorch CPU-only...")
        pytorch_installed = run_command(
            [sys.executable, "-m", "pip", "install", 
             "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cpu"],
            "Installing PyTorch CPU-only"
        )
    
    elif choice == "4":
        print("\n  📥 Installing PyTorch with CUDA 12.1 support...")
        pytorch_installed = run_command(
            [sys.executable, "-m", "pip", "install", 
             "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cu121"],
            "Installing PyTorch CUDA 12.1"
        )
    
    elif choice == "0":
        print("\n  ⏭️  Skipping PyTorch (assuming already installed)")
        pytorch_installed = True
    
    else:
        print("\n  ❌ Invalid choice!")
        return False
    
    if not pytorch_installed:
        print("\n  ⚠️  PyTorch installation had issues, but continuing...")
    
    # Install remaining dependencies
    print("\n3️⃣  Installing remaining dependencies...")
    
    # Read requirements.txt
    try:
        with open("requirements.txt", "r") as f:
            requirements = [
                line.strip() 
                for line in f 
                if line.strip() and not line.startswith("#")
            ]
        
        print(f"\n  📋 Found {len(requirements)} packages to install")
        
        # Install without torch/torchvision/torchaudio (already done)
        packages_to_install = [
            pkg for pkg in requirements 
            if not any(name in pkg.lower() for name in 
                      ["torch", "torchvision", "torchaudio"])
        ]
        
        if packages_to_install:
            if run_command(
                [sys.executable, "-m", "pip", "install"] + packages_to_install,
                f"Installing {len(packages_to_install)} packages"
            ):
                print(f"\n  ✅ All {len(packages_to_install)} packages installed!")
            else:
                print("\n  ⚠️  Some packages failed to install")
        
    except FileNotFoundError:
        print("\n  ❌ requirements.txt not found!")
        return False
    
    # Verify installation
    print("\n4️⃣  Verifying installation...")
    
    # Check PyTorch
    try:
        import torch
        print(f"  ✅ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"     ✅ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print(f"     ℹ️  CUDA not available (will use CPU)")
    except ImportError:
        print(f"  ❌ PyTorch not installed!")
        return False
    
    # Check OpenCV
    try:
        import cv2  # type: ignore
        print(f"  ✅ OpenCV {cv2.__version__}")
    except ImportError:
        print(f"  ❌ OpenCV not installed!")
        return False
    
    # Check Flask
    try:
        import flask  # type: ignore
        print(f"  ✅ Flask {flask.__version__}")
    except ImportError:
        print(f"  ❌ Flask not installed!")
        return False
    
    # Check MTCNN
    try:
        import mtcnn  # type: ignore
        print(f"  ✅ MTCNN available")
    except ImportError:
        print(f"  ⚠️  MTCNN not installed (trying to install now...)")
        run_command(
            [sys.executable, "-m", "pip", "install", "mtcnn"],
            "Installing MTCNN"
        )
    
    print("\n" + "=" * 70)
    print("✅ INSTALLATION COMPLETE!")
    print("=" * 70)
    print("\n📝 Next steps:")
    print("  1. python organize_dataset.py")
    print("  2. python train_model.py")
    print("  3. python api/app.py (in another terminal)")
    print("  4. Open frontend/upload.html")
    print("\n" + "=" * 70)
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n❌ Installation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
