# Face Recognition System - Quick Start (5 Phút)

## ⚡ Bắt Đầu Nhanh Chóng

### 1️⃣ Cài Đặt Môi Trường (1 phút)

```bash
# Tạo virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Cách 1: Cài đặt tự động (được khuyến nghị)
python install_dependencies.py

# Cách 2: Cài đặt thủ công
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> 💡 **Nếu gặp lỗi phiên bản torch:**
> 
> Script `install_dependencies.py` sẽ giúp bạn chọn phiên bản PyTorch phù hợp:
> 
> ```bash
> python install_dependencies.py
> # Chọn: 1 (Latest), 2 (CUDA 11.8), 3 (CPU), hoặc 4 (CUDA 12.1)
> ```
>
> **Hoặc cài thủ công:**
> ```bash
> # Cài torch mới nhất
> pip install torch torchvision torchaudio
> 
> # Cài theo GPU của bạn - CUDA 11.8
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
> 
> # Chỉ CPU (nếu không có GPU)
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
> ```

### 2️⃣ Tổ Chức Dataset (1 phút)

```bash
# Chuyển đổi dataset từ cấu trúc hiện tại sang train/val/test
python organize_dataset.py
```

### 3️⃣ Huấn Luyện Model (2 phút khởi động)

```bash
# Bắt đầu training (sẽ mất 30+ phút tùy theo dữ liệu)
python train_model.py
```

> ⏳ Huấn luyện sẽ diễn ra trong khi bạn chạy các bước tiếp theo

### 4️⃣ Khởi Động API Server (1 phút)

```bash
# Trong terminal khác
python api/app.py
```

### 5️⃣ Mở Web Interface

```bash
# Mở trình duyệt với file:// URL
frontend/upload.html
```

---

## 🎯 Điều Khiển Cơ Bản

### 📸 Nhận Diện Khuôn Mặt

1. Mở `http://localhost:8000/upload.html` (nếu serve)
2. Tab "Recognize"
3. Tải ảnh lên
4. Xem kết quả

### 👤 Đăng Ký Khuôn Mặt Mới

1. Tab "Register"
2. Nhập tên người
3. Chọn 3-5 ảnh
4. Nhấn "Register Face"

### 🎥 Real-time Webcam

```bash
python realtime/webcam_detection.py
```

---

## 🔧 Điều Chỉnh Nhanh

### Giảm thời gian training

```yaml
# config/config.yaml
training:
  epochs: 10  # Giảm từ 100 xuống 10 (để test)
  batch_size: 8  # Giảm batch size
```

### Nếu hết memory

```yaml
training:
  batch_size: 8  # Giảm từ 32
```

### Sử dụng CPU thay vì GPU

```yaml
training:
  device: "cpu"
```

---

## ✅ Kiểm Tra Hoạt Động

```bash
# Kiểm tra API
curl http://localhost:5000/health

# Kiểm tra dataset
python organize_dataset.py --verify-only

# Kiểm tra model
ls checkpoints/
```

---

## 📋 Checklist Bước Nhất

- [ ] Python 3.8+ cài đặt
- [ ] Virtual environment tạo
- [ ] Dependencies cài xong
- [ ] Dataset tổ chức (train/val/test)
- [ ] Training bắt đầu
- [ ] API server chạy
- [ ] Web interface hoạt động

---

## 🚀 Các Lệnh Hữu Ích

```bash
# Xem status training
tail -f logs/training_*.log

# Xem GPU usage
nvidia-smi -l 1

# Tạm dừng training
Ctrl+C

# Tiếp tục từ checkpoint
python train_model.py --resume checkpoints/best_model.pth
```

---

## ❓ Vấn Đề Thường Gặp

| Vấn Đề | Giải Pháp |
|--------|----------|
| `ModuleNotFoundError: torch` | `pip install torch` |
| `CUDA out of memory` | Giảm `batch_size` trong config |
| `Model not found` | Chạy training trước |
| `Port 5000 đang sử dụng` | Đóng app khác hoặc `python api/app.py --port 5001` |

---

**Xong! Bây giờ bạn có thể bắt đầu sử dụng Face Recognition System! 🎉**

Để biết thêm chi tiết, xem [README.md](README.md) hoặc [SETUP_GUIDE.md](SETUP_GUIDE.md)
