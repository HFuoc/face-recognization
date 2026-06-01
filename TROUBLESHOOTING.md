# 🔧 Troubleshooting Guide - Cách Khắc Phục Lỗi Cài Đặt

## ❌ Lỗi Thường Gặp & Giải Pháp

### 1. Lỗi PyTorch Version

**❌ Lỗi:**
```
ERROR: Could not find a version that satisfies the requirement torch==2.0.1
```

**✅ Giải Pháp:**

Phiên bản cũ của PyTorch không còn trên PyPI. Làm như sau:

```bash
# Bước 1: Xóa phiên bản cũ
pip uninstall torch torchvision torchaudio -y

# Bước 2: Cài phiên bản mới nhất
pip install torch torchvision torchaudio

# Hoặc sử dụng script tự động
python install_dependencies.py
```

**Lựa chọn PyTorch theo GPU:**

```bash
# GPU NVIDIA (CUDA 11.8) - KHUYẾN NGHỊ
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# GPU NVIDIA mới (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Chỉ CPU (không có GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

---

### 2. Lỗi "No module named 'torch'"

**❌ Lỗi:**
```
ModuleNotFoundError: No module named 'torch'
```

**✅ Giải Pháp:**

```bash
# Kiểm tra virtual environment đã activate chưa
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# Cài PyTorch
pip install torch torchvision torchaudio

# Hoặc sử dụng script
python install_dependencies.py
```

---

### 3. Lỗi "CUDA out of memory"

**❌ Lỗi:**
```
RuntimeError: CUDA out of memory
```

**✅ Giải Pháp:**

Giảm batch size trong `config/config.yaml`:

```yaml
training:
  batch_size: 8  # Giảm từ 32 xuống 8 (hoặc thấp hơn)
```

Hoặc sử dụng CPU:

```yaml
training:
  device: "cpu"
```

---

### 4. Lỗi "pip is configured with locations that require TLS/SSL"

**❌ Lỗi:**
```
ERROR: pip is configured with locations that require TLS/SSL
```

**✅ Giải Pháp:**

```bash
# Cách 1: Upgrade pip
python -m pip install --upgrade pip

# Cách 2: Cài từ pip.pypa.io
pip install -i https://pypi.org/simple/ torch
```

---

### 5. Lỗi "Microsoft Visual C++ Build Tools"

**❌ Lỗi (Windows):**
```
error: Microsoft Visual C++ 14.0 or greater is required
```

**✅ Giải Pháp:**

1. Download Visual C++ Build Tools:
   https://visualstudio.microsoft.com/downloads/
2. Chọn "Desktop development with C++"
3. Cài đặt
4. Khởi động lại terminal
5. Chạy lại cài đặt

---

### 6. Lỗi "No module named 'cv2'"

**❌ Lỗi:**
```
ModuleNotFoundError: No module named 'cv2'
```

**✅ Giải Pháp:**

```bash
pip install opencv-python opencv-contrib-python

# Hoặc cài tất cả dependencies
pip install -r requirements.txt
```

---

### 7. Lỗi "No module named 'mtcnn'"

**❌ Lỗi:**
```
ModuleNotFoundError: No module named 'mtcnn'
```

**✅ Giải Pháp:**

```bash
pip install mtcnn

# Hoặc cài lại tất cả dependencies
pip install -r requirements.txt
```

---

### 8. Lỗi "OSError: [Errno 2] No such file or directory"

**❌ Lỗi:**
```
OSError: [Errno 2] No such file or directory: 'requirements.txt'
```

**✅ Giải Pháp:**

```bash
# Kiểm tra thư mục hiện tại
cd d:\AI\face-recognization

# Hoặc chỉ định đường dẫn đầy đủ
pip install -r d:\AI\face-recognization\requirements.txt
```

---

### 9. Lỗi Connection Timeout

**❌ Lỗi:**
```
pip._vendor.urllib3.exceptions.ReadTimeoutError
```

**✅ Giải Pháp:**

```bash
# Tăng timeout
pip install --default-timeout=1000 -r requirements.txt

# Hoặc sử dụng PyPI mirror
pip install -i https://mirrors.aliyun.com/pypi/simple/ torch
```

---

### 10. Lỗi "pkg-config is not installed"

**❌ Lỗi (Linux):**
```
ERROR: pkg-config is not installed
```

**✅ Giải Pháp:**

```bash
# Ubuntu/Debian
sudo apt-get install pkg-config

# Fedora/RHEL
sudo dnf install pkg-config

# Mac
brew install pkg-config
```

---

## 🔍 Kiểm Tra Cài Đặt

### Verify Installation

```bash
# Kiểm tra tất cả dependencies
python health_check.py

# Hoặc kiểm tra riêng
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "import flask; print(f'Flask: {flask.__version__}')"
python -c "import mtcnn; print('MTCNN: OK')"
```

### Expected Output

```
PyTorch: 2.x.x
CUDA: True (hoặc False nếu không có GPU)
OpenCV: 4.x.x
Flask: 2.x.x
MTCNN: OK
```

---

## 🆘 Nếu Vẫn Không Thành Công

### Cách 1: Xóa & Cài Lại Toàn Bộ

```bash
# 1. Xóa virtual environment
rmdir venv /s /q  # Windows
rm -rf venv       # Linux/Mac

# 2. Tạo virtual environment mới
python -m venv venv
venv\Scripts\activate  # Windows

# 3. Cài lại từ đầu
python -m pip install --upgrade pip
python install_dependencies.py
```

### Cách 2: Sử Dụng Conda (Thay thế venv)

```bash
# Tạo environment
conda create -n face-recognition python=3.9

# Activate
conda activate face-recognition

# Cài PyTorch
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Cài dependencies
pip install -r requirements.txt
```

### Cách 3: Sử Dụng Docker (Nếu có)

```bash
# Build image
docker build -t face-recognition .

# Run container
docker run -it face-recognition
```

---

## 📋 Checklist Troubleshooting

- [ ] Python 3.8+ cài đặt?
- [ ] Virtual environment đã activate?
- [ ] pip đã update? (`pip install --upgrade pip`)
- [ ] PyTorch cài đặt? (`python -c "import torch"`)
- [ ] OpenCV cài đặt? (`python -c "import cv2"`)
- [ ] MTCNN cài đặt? (`python -c "import mtcnn"`)
- [ ] requirements.txt đã đọc chưa?
- [ ] Kết nối internet bình thường?

---

## 💡 Pro Tips

1. **Sử dụng Script Tự Động**
   ```bash
   python install_dependencies.py
   ```

2. **Xem Log Chi Tiết**
   ```bash
   pip install -v torch  # verbose mode
   ```

3. **Cài Offline** (nếu cần)
   ```bash
   pip download -r requirements.txt -d ./packages
   pip install -r requirements.txt --no-index --find-links ./packages
   ```

4. **Kiểm Tra Phiên Bản PyTorch Tương Thích**
   ```bash
   python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
   ```

---

## 🔗 Tài Liệu Thêm

- [PyTorch Installation Guide](https://pytorch.org/get-started/locally/)
- [pip Documentation](https://pip.pypa.io/en/stable/)
- [Virtual Environments](https://docs.python.org/3/tutorial/venv.html)

---

**Nếu vẫn gặp vấn đề, liên hệ support hoặc tham khảo README.md! 🚀**
