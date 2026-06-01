# Face Recognition System - Setup Guide

Hướng dẫn chi tiết để thiết lập và chạy hệ thống nhận diện khuôn mặt.

## 📋 Yêu cầu Hệ thống

- **Python**: 3.8 hoặc cao hơn
- **GPU** (tùy chọn): CUDA 11.0+ cho huấn luyện nhanh hơn
- **RAM**: 8GB tối thiểu (16GB khuyến nghị)
- **Dung lượng**: 10GB cho dataset và models

## 🚀 Bước 1: Chuẩn Bị Ban Đầu

### 1.1 Tạo Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 1.2 Cài Đặt Dependencies

#### 🤖 Cách 1: Cài Tự Động (Được Khuyến Nghị)

```bash
# Chạy script installer thông minh
python install_dependencies.py
```

Script sẽ:
1. Kiểm tra phiên bản Python
2. Cập nhật pip
3. Hỏi bạn chọn phiên bản PyTorch
4. Cài đặt tất cả dependencies
5. Kiểm tra xem mọi thứ hoạt động đúng không

#### 🔧 Cách 2: Cài Thủ Công

**Bước 1: Cập nhật pip**
```bash
python -m pip install --upgrade pip
```

**Bước 2: Cài đặt PyTorch (chọn một trong các tuỳ chọn dưới)**

```bash
# Tuỳ chọn A: Phiên bản mới nhất (KHUYẾN NGHỊ)
pip install torch torchvision torchaudio

# Tuỳ chọn B: Với CUDA 11.8 (cho GPU NVIDIA cũ hơn)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Tuỳ chọn C: CPU-only (nếu không có GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Tuỳ chọn D: Với CUDA 12.1 (cho GPU NVIDIA mới)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Bước 3: Cài các dependencies còn lại**
```bash
pip install -r requirements.txt
```

**Bước 4: Kiểm tra PyTorch đã cài đúng**
```bash
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

**Nếu gặp lỗi phiên bản torch:**

Vấn đề thường xảy ra vì PyPI không có phiên bản cũ của torch. Giải pháp:

```bash
# Xóa PyTorch cũ
pip uninstall torch torchvision torchaudio -y

# Cài phiên bản mới
pip install torch torchvision torchaudio
```

**Xử lý các lỗi khác:**

```bash
# Nếu gặp lỗi dlib (thường gặp)
# Bỏ qua, dlib là tùy chọn, hệ thống dùng MTCNN

# Nếu gặp lỗi build tools
# Windows: Cài Visual C++ Build Tools từ Microsoft
# Linux: sudo apt-get install build-essential
# Mac: xcode-select --install
```

### ✅ Xác Nhận Cài Đặt

```bash
python health_check.py
```

Output sẽ hiển thị:
- ✅ PyTorch version
- ✅ CUDA availability
- ✅ Tất cả files & folders
- ✅ Dependencies status

### 1.3 Tạo Cấu Trúc Thư Mục

```bash
python setup.py
```

## 📁 Bước 2: Tổ Chức Dataset

### Cấu Trúc Hiện Tại

Dữ liệu hiện tại của bạn nằm trong `dataset/` với cấu trúc:

```
dataset/
├── Antony Star/
├── ariana grande/
├── Billie Eilish/
...
```

### Chuyển Đổi Sang Cấu Trúc Train/Val/Test

```bash
# Tự động chia 70% train, 15% validation, 15% test
python organize_dataset.py --source dataset --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15

# Chỉ kiểm tra cấu trúc (không sao chép)
python organize_dataset.py --source dataset --verify-only
```

Kết quả:

```
dataset/
├── train/
│   ├── Person_01/
│   │   ├── img1.jpg
│   │   └── ...
│   └── ...
├── validation/
│   └── ...
└── test/
    └── ...
```

## 🎓 Bước 3: Huấn Luyện Model

### 3.1 Kiểm Tra Config

Mở `config/config.yaml` và xem xét các tham số:

```yaml
training:
  epochs: 100           # Số epochs
  batch_size: 32        # Batch size (giảm nếu hết bộ nhớ)
  learning_rate: 0.001  # Learning rate
  device: "cuda"        # "cuda" hoặc "cpu"

dataset:
  image_size: 224       # Kích thước ảnh
```

### 3.2 Chạy Training

```bash
# Training với config mặc định
python train_model.py

# Training với config tùy chỉnh
python train_model.py --config config/config.yaml

# Tiếp tục từ checkpoint
python train_model.py --resume checkpoints/latest_model.pth
```

### 3.3 Theo Dõi Training

- Logs được lưu trong `logs/` với timestamp
- Checkpoints tốt nhất được lưu trong `checkpoints/best_model.pth`
- Xem TensorBoard (nếu cài đặt):
  ```bash
  tensorboard --logdir logs/
  ```

## 🌐 Bước 4: Khởi Động API Server

### 4.1 Bắt Đầu Server

```bash
python api/app.py
```

Output:
```
 * Running on http://0.0.0.0:5000
```

### 4.2 Kiểm Tra Health

```bash
curl http://localhost:5000/health
```

Kết quả:
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00",
  "model_loaded": true
}
```

## 🖥️ Bước 5: Sử Dụng Web Interface

### Lựa Chọn 1: Mở File Trực Tiếp

```bash
# Mở frontend/upload.html trong trình duyệt
# Windows
start frontend/upload.html

# Linux
xdg-open frontend/upload.html

# Mac
open frontend/upload.html
```

### Lựa Chọn 2: Serve với HTTP Server

```bash
# Python 3.7+
python -m http.server 8000 --directory frontend

# Python 3.9+
python -m http.server 8000 --directory frontend --bind 127.0.0.1
```

Truy cập: `http://localhost:8000/upload.html`

## 🎥 Bước 6: Real-time Webcam Detection

### 6.1 Webcam Trực Tiếp

```bash
python realtime/webcam_detection.py

# Tuỳ chọn: Đặc định camera
python realtime/webcam_detection.py --camera 0
```

Điều khiển:
- `q`: Thoát
- `s`: Lưu frame hiện tại

### 6.2 Xử Lý Video File

```bash
# Xử lý video và lưu kết quả
python realtime/stream_detection.py input_video.mp4 --output output_video.mp4

# Xử lý nhanh (bỏ qua frame)
python realtime/stream_detection.py input_video.mp4 --output output_video.mp4 --skip-frames 2
```

## 📱 Bước 7: Đăng Ký Khuôn Mặt Mới

### Phương pháp 1: Web Interface

1. Mở `http://localhost:8000/upload.html`
2. Tab "Register"
3. Nhập tên người
4. Kéo thả 3-5 ảnh khuôn mặt
5. Nhấn "Register Face"

### Phương pháp 2: API Request

```bash
curl -X POST \
  -F "person_name=John Doe" \
  -F "files[]=@photo1.jpg" \
  -F "files[]=@photo2.jpg" \
  http://localhost:5000/api/register
```

## 🔍 Bước 8: Nhận Diện Khuôn Mặt

### Phương pháp 1: Web Interface

1. Tab "Recognize"
2. Kéo thả ảnh hoặc click để chọn
3. Xem kết quả

### Phương pháp 2: API Request

```bash
curl -X POST -F "file=@photo.jpg" http://localhost:5000/api/recognize

# Kết quả
{
  "success": true,
  "faces": [
    {
      "person_name": "John Doe",
      "confidence": 0.95,
      "bbox": [100, 50, 300, 250]
    }
  ]
}
```

## 🔧 Khắc Phục Sự Cố

### Vấn đề: "No module named 'torch'"

```bash
pip install torch torchvision
```

### Vấn đề: CUDA out of memory

```yaml
# Trong config.yaml
training:
  batch_size: 16  # Giảm từ 32 xuống 16
```

### Vấn đề: Model không tìm thấy

Chắc chắn bạn đã:
1. Hoàn thành training
2. Checkpoints được lưu trong `checkpoints/best_model.pth`
3. API server được khởi động TRƯỚC khi upload ảnh

### Vấn đề: Độ chính xác thấp

- Tăng số epochs: `epochs: 200`
- Thêm dữ liệu training
- Cải thiện điều kiện ánh sáng
- Tăng số ảnh trên mỗi người (tối thiểu 10-15)

## 📊 Cấu Hình Nâng Cao

### Thay Đổi Model Architecture

```yaml
model:
  architecture: "mobilenet_v2"  # Hoặc efficientnet_b0
  embedding_dim: 128
```

### Thay Đổi Loss Function

```yaml
training:
  loss_function: "arcface"  # Hoặc cosface, triplet
  margin: 0.5
```

### Điều Chỉnh API

```yaml
api:
  host: "0.0.0.0"
  port: 5000
  debug: false
  max_file_size: 16777216  # 16MB
```

## 📈 Công Thức Tính Toán

### Confidence Threshold

```
similarity = 1 - cosine_distance(embedding1, embedding2)
if similarity >= threshold:
    recognized
else:
    unknown
```

Giá trị mặc định: `threshold = 0.5`

## 🔒 Bảo Mật

- Các embedding được lưu trong `embeddings/face_database.pkl`
- Không lưu ảnh gốc, chỉ lưu vectors
- Sử dụng HTTPS trong production
- Validate tất cả file uploads

## 📚 Tài Liệu Tham Khảo

- [PyTorch Documentation](https://pytorch.org/docs/)
- [MTCNN Face Detection](https://github.com/ipazc/mtcnn)
- [Flask API](https://flask.palletsprojects.com/)
- [OpenCV](https://docs.opencv.org/)

## 🎯 Các Bước Tiếp Theo

1. **Tối ưu hóa**: Chuyển sang ONNX format cho deployment
2. **Mở rộng**: Thêm authentication cho API
3. **Nâng cấp**: Huấn luyện trên GPU multi-GPU
4. **Triển khai**: Deploy lên cloud (AWS, Azure, GCP)

## 💡 Mẹo & Thủ Thuật

### Huấn Luyện Nhanh Hơn

- Giảm `image_size` xuống 160
- Tăng `batch_size` (nếu có đủ RAM)
- Sử dụng `skip_frames` trong video processing

### Nhận Diện Chính Xác Hơn

- Thêm 50+ ảnh cho mỗi người
- Ảnh từ nhiều góc độ khác nhau
- Các điều kiện ánh sáng khác nhau
- Với/không có kính mắt, mũ, ...

### Giám Sát Training

```bash
# Theo dõi GPU usage
nvidia-smi -l 1  # Cập nhật mỗi giây

# Theo dõi CPU usage
watch -n 1 'top -b -n 1 | head -20'
```

## 📞 Hỗ Trợ

Nếu gặp vấn đề:

1. Kiểm tra logs: `logs/training_*.log`
2. Xem README.md để biết chi tiết
3. Kiểm tra các vấn đề thường gặp ở trên

---

**Chúc bạn thành công với Face Recognition System! 🎉**
