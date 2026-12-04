# Interactive Object Removal (SAM 2 + OpenCV + LaMa)

Hệ thống xóa vật thể tương tác thông minh cho phép người dùng **click trực tiếp vào đối tượng cần xóa** trên ảnh và tự động tái tạo phần nền bị khuyết một cách tự nhiên, đồng thời bảo toàn nguyên vẹn độ sắc nét của vùng nền gốc xung quanh.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![SAM 2](https://img.shields.io/badge/Segmentation-SAM%202.1-0078d4)
![LaMa](https://img.shields.io/badge/Inpainting-LaMa-2ea44f)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5c3ee8)

---

## 1. Mô tả dự án

Trong chỉnh sửa ảnh thực tế, việc xóa người đi bộ, biển báo, rác hoặc vật thể thừa thường đòi hỏi thao tác tô chọn thủ công tỉ mỉ và dễ để lại vết mờ (blur) hoặc viền lem (halo) trên ảnh.

Dự án này xây dựng một **pipeline thị giác máy tính hoàn chỉnh (End-to-End)** gồm 3 giai đoạn nối tiếp:

1. **Phân đoạn tương tác (Interactive Segmentation):** Người dùng chỉ cần click điểm chọn (chọn vật thể / loại trừ vùng thừa), hệ thống tự động tách mặt nạ chính xác của vật thể.
2. **Xử lý hậu kỳ mặt nạ (Mask Post-Processing):** Mở rộng vùng mặt nạ để bao trọn viền mờ và tạo mặt nạ chuyển tiếp mềm (soft alpha mask).
3. **Khôi phục nền (Background Inpainting):** Tái tạo phần nền bị che khuyết dựa trên ngữ cảnh toàn cục của ảnh và hòa trộn mượt vào ảnh gốc.

---

## 2. Kiến thức và Kỹ thuật cốt lõi

### Phân đoạn theo gợi ý điểm (Promptable Segmentation — SAM 2)
* **Tách lớp Image Encoder & Mask Decoder:** Ảnh gốc chỉ cần mã hóa (encode) **một lần duy nhất** khi tải lên (`set_image`). Mỗi thao tác click thêm điểm dương (foreground = `1`) hoặc điểm âm (background = `0`) chỉ chạy lại bộ giải mã nhẹ (`predict_mask`), giúp phản hồi tương tác gần như tức thời.
* **Đánh giá độ tin cậy theo IoU:** Tự động chọn mặt nạ ứng viên có điểm dự đoán IoU cao nhất để đảm bảo ranh giới bám sát vật thể.

### Hậu kỳ mặt nạ bằng Hình thái học & Làm mềm biên (OpenCV)
* **Giãn nở mặt nạ (Morphological Dilation):** Sử dụng nhân hình elip (`cv2.MORPH_ELLIPSE`) mở rộng mặt nạ ra ngoài vài pixel so với kết quả SAM 2. Bước này loại bỏ triệt để hiện tượng còn sót viền màu áo/tóc hoặc bóng sát biên (halo artifact) khi khôi phục nền.
* **Hòa trộn biên mềm (Gaussian Feathering & Alpha Blending):** Tạo bản đồ trọng số liên tục `blend_alpha` trong dải `[0.0, 1.0]` để pha trộn kết quả khôi phục vào ảnh gốc:
  * Vùng ngoài mặt nạ (`alpha = 0.0`): Giữ nguyên **100% pixel sắc nét từ ảnh gốc**.
  * Vùng ranh giới (`0.0 < alpha < 1.0`): Chuyển màu mượt, không để lại đường cắt cứng.
  * Vùng lõi vật thể (`alpha = 1.0`): Lấy toàn bộ kết cấu nền mới do mô hình tái tạo.

### Khôi phục vùng khuyết lớn (Large Mask Inpainting — LaMa)
* **Fast Fourier Convolutions (FFC):** Khác với CNN truyền thống chỉ có trường tiếp nhận cục bộ, LaMa xử lý đặc trưng trong miền tần số, cho phép mô hình nắm bắt cấu trúc dài và họa tiết lặp lại trên toàn ảnh (vạch kẻ đường, đường chân trời bãi biển, vân gỗ, bãi cỏ).
* **Quản lý bộ nhớ với ảnh độ phân giải cao:** Hỗ trợ kiểm soát giới hạn cạnh lớn nhất (`max_size`) để tránh tràn VRAM/RAM, tự động chuẩn hóa lại kích thước đầu ra khớp tuyệt đối với ảnh gốc (kể cả ảnh có kích thước cạnh lẻ).

---

## 3. Mô hình và Công nghệ sử dụng

| Thành phần | Mô hình / Thư viện | Vai trò trong hệ thống |
| :--- | :--- | :--- |
| **Deep Learning Framework** | PyTorch | Nền tảng suy luận trên GPU (CUDA) và CPU |
| **Object Segmentation** | **SAM 2.1** (`sam2.1_hiera_tiny.pt`) | Tách mặt nạ vật thể theo tọa độ click tương tác |
| **Mask Processing** | OpenCV (`cv2`), NumPy | Phép giãn nở hình thái học, lọc Gaussian và hòa trộn ảnh |
| **Background Inpainting** | **LaMa** (`simple-lama-inpainting` / `big-lama.pt`) | Tái tạo kết cấu và cấu trúc nền tại vùng khuyết |
| **Thử nghiệm & Trực quan hóa** | Jupyter Notebook, Matplotlib, Pillow | Dựng prototype, kiểm thử và xuất cặp ảnh so sánh Trước/Sau |
| **Đánh giá & Triển khai (Giai đoạn 2–3)** | LPIPS, Scikit-Image, FastAPI, Gradio | Đo PSNR/SSIM/LPIPS, đóng gói REST API và giao diện web |

---

## 4. Cấu trúc thư mục dự án

```text
interactive-object-removal/
├── assets/
│   └── week1_samples/             # Lưu ảnh kết quả và cặp ảnh so sánh Before/After
├── data/
│   └── raw_images/                # Tập ảnh thực tế đa bối cảnh (đường phố, bãi cỏ, bãi biển, nội thất)
├── notebooks/
│   └── 01_prototype_pipeline.ipynb # Notebook thử nghiệm trọn vẹn luồng SAM 2 -> OpenCV -> LaMa
├── src/
│   ├── __init__.py
│   ├── segmentor.py               # Module phân đoạn tương tác SAM 2 (InteractiveSegmentor)
│   ├── mask_processor.py          # Module hậu kỳ mặt nạ OpenCV (refine_mask)
│   ├── inpainter.py               # Module khôi phục nền LaMa & Alpha Blending (BackgroundInpainter)
│   ├── engine.py                  # [Tuần 2] Class Pipeline thống nhất hỗ trợ Undo/Redo & Hybrid Mask
│   └── evaluator.py               # [Tuần 2] Script đánh giá định lượng PSNR, SSIM, LPIPS
├── tests/
│   ├── batch_visual_test.py       # Công cụ GUI kiểm thử nhanh hàng loạt ảnh bằng thao tác click
│   └── test_week1_pipeline.py     # Script kiểm thử tự động (Unit Test + Integration Benchmark)
├── weights/
│   └── sam2.1_hiera_tiny.pt       # Trọng số SAM 2 (được loại trừ trong .gitignore)
├── .gitignore
└── README.md
```

---

## 5. Hướng dẫn cài đặt và chạy thử

### Bước 1: Clone mã nguồn và tạo môi trường ảo
```bash
git clone [https://github.com/anoghnmhin/interactive-object-removal.git](https://github.com/anoghnmhin/interactive-object-removal.git)
cd interactive-object-removal

python -m venv .venv
# Kích hoạt trên Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Kích hoạt trên Linux / macOS:
# source .venv/bin/activate
```

### Bước 2: Cài đặt thư viện cần thiết
Cài đặt PyTorch (phiên bản CUDA hoặc CPU phù hợp với máy), SAM 2 và các gói xử lý ảnh:
```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install opencv-python numpy pillow matplotlib simple-lama-inpainting
pip install git+[https://github.com/facebookresearch/sam2.git](https://github.com/facebookresearch/sam2.git)
```

### Bước 3: Chuẩn bị trọng số mô hình
* **SAM 2:** Tải file `sam2.1_hiera_tiny.pt` từ trang phát hành chính thức của Meta SAM 2 và đặt vào thư mục `weights/sam2.1_hiera_tiny.pt`.
* **LaMa:** File trọng số `big-lama.pt` (~196 MB) sẽ được `simple-lama-inpainting` tự động tải về bộ nhớ đệm ở lần chạy đầu tiên.

### Bước 4: Chạy thử nghiệm
* **Chạy Notebook Prototype:** Mở `notebooks/01_prototype_pipeline.ipynb` để xem trực quan từng bước của pipeline.
* **Kiểm thử tương tác trên nhiều ảnh:** Chép ảnh vào `data/raw_images/` và chạy:
  ```bash
  python tests/batch_visual_test.py
  ```
  *(Click trái: chọn vật thể | Click phải: loại trừ | `Space`: xóa vật thể | `+/-`: chỉnh độ giãn nở | `S`: lưu ảnh Trước/Sau | `N`/`P`: chuyển ảnh)*
* **Chạy kiểm thử tự động toàn bộ pipeline:**
  ```bash
  python tests/test_week1_pipeline.py
  ```

---

## 6. Quy trình triển khai (Roadmap)

### Giai đoạn 1 — Xây dựng Core Prototype Pipeline *(Đã hoàn thành)*
- [x] Thiết lập môi trường, cấu trúc dự án chuẩn module hóa (`src/`).
- [x] Tích hợp **SAM 2** (`src/segmentor.py`) hỗ trợ tương tác đa điểm dương/âm.
- [x] Xây dựng bộ xử lý hậu kỳ mặt nạ **OpenCV** (`src/mask_processor.py`) với dilation và soft alpha blending.
- [x] Tích hợp **LaMa** (`src/inpainter.py`) để khôi phục nền và bảo toàn độ nét vùng ngoài mặt nạ.
- [x] Xây dựng Notebook thử nghiệm (`01_prototype_pipeline.ipynb`), công cụ test hàng loạt (`batch_visual_test.py`) và bộ test tự động (`test_week1_pipeline.py`).

### Giai đoạn 2 — Tối ưu chất lượng & Đánh giá định lượng *(Đang triển khai)*
- [ ] **ROI Cropping cho ảnh độ phân giải cao (4K):** Chỉ cắt vùng chứa vật thể kèm lề ngữ cảnh (context margin) đưa vào LaMa thay vì thu nhỏ toàn ảnh, giữ nguyên độ nét gốc của vùng tái tạo.
- [ ] **Hybrid Mask (SAM 2 + Cọ vẽ thủ công):** Cho phép tô bổ sung mặt nạ để xóa triệt để bóng đổ và phản chiếu trên mặt sàn/tường.
- [ ] **Thống nhất kiến trúc (`src/engine.py`):** Đóng gói toàn bộ luồng xử lý kèm cơ chế quản lý trạng thái Undo