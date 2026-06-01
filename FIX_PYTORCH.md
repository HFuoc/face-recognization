# 🔧 Fix PyTorch Installation - Hướng Dẫn Nhanh

## 🎯 Bạn Gặp Lỗi Nào?

### Lỗi 1: "Could not find a version that satisfies the requirement torch==2.0.1"

```
ERROR: Could not find a version that satisfies the requirement torch==2.0.1
```

**✅ Giải Pháp (3 bước):**

1. **Xóa phiên bản cũ:**
   ```bash
   pip uninstall torch torchvision torchaudio -y
   ```

2. **Cài phiên bản mới:**
   ```bash
   pip install torch torchvision torchaudio
   ```

3. **Kiểm tra:**
   ```bash
   python -c "import torch; print(torch.__version__)"
   ```

---

## 🚀 3 Cách Cài PyTorch

### Cách 1: Cài Tự Động (KHUYẾN NGHỊ ⭐)

```bash
python install_dependencies.py
```

Chương trình sẽ hỏi bạn chọn:
- 1: Latest (mới nhất)
- 2: CUDA 11.8 (GPU cũ)
- 3: CPU only (không GPU)
- 4: CUDA 12.1 (GPU mới)

### Cách 2: Cài Thủ Công - Chọn Theo GPU

**A. GPU NVIDIA (CUDA 11.8) - Phổ Biến Nhất**
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**B. GPU NVIDIA Mới (CUDA 12.1)**
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**C. CPU Only (Không GPU)**
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**D. Phiên Bản Mới Nhất (Tự Động Chọn)**
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio
```

### Cách 3: Cài Conda (Thay Thế pip)

```bash
# Nếu có conda cài đặt
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

---

## 🔍 Kiểm Tra Cài Đặt

```bash
# Kiểm tra phiên bản
python -c "import torch; print(f'PyTorch: {torch.__version__}')"

# Kiểm tra CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Nếu có CUDA, xem GPU
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

**Expected Output:**
```
PyTorch: 2.1.0 (hoặc phiên bản khác)
CUDA available: True (hoặc False nếu CPU-only)
GPU: NVIDIA GeForce RTX 3060 (hoặc tên GPU của bạn)
```

---

## ⚠️ Nếu Vẫn Không Được

### Option 1: Cài Lại Hoàn Toàn

```bash
# Xóa toàn bộ venv
rmdir venv /s /q  # Windows
# rm -rf venv     # Linux/Mac

# Tạo venv mới
python -m venv venv
venv\Scripts\activate  # Windows

# Cài mới
python -m pip install --upgrade pip
python install_dependencies.py
```

### Option 2: Check Xem GPU Loại Gì

```bash
# Windows: Xem Device Manager (NVIDIA GPU)
# Linux: nvidia-smi
# Mac: system_profiler SPDisplaysDataType
```

Sau đó cài PyTorch phù hợp:
- NVIDIA GPU → CUDA 11.8 hoặc 12.1
- AMD GPU → ROCm version
- Không GPU → CPU only

### Option 3: Xem Tệp Logs

```bash
# Khi cài, thêm -v để xem chi tiết
pip install -v torch
```

---

## 📋 Checklist

- [ ] `pip uninstall torch -y` ✓
- [ ] Chọn CUDA version phù hợp ✓
- [ ] `pip install torch...` thành công ✓
- [ ] `python -c "import torch"` không lỗi ✓
- [ ] Chạy `pip install -r requirements.txt` ✓
- [ ] Chạy `python health_check.py` ✓

---

## 🎯 Kết Quả

Khi xong, bạn sẽ có:

```bash
✅ PyTorch cài xong
✅ Tất cả dependencies cài xong
✅ Sẵn sàng chạy training

Tiếp theo:
python organize_dataset.py
python train_model.py
```

---

**Nếu vẫn gặp vấn đề, xem [TROUBLESHOOTING.md](TROUBLESHOOTING.md) để có hướng dẫn chi tiết hơn! 🚀**
