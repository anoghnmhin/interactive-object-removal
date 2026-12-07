# Object Detection & Removal Pipeline (YOLO11 + SAM 2.1 + OpenCV + LaMa)

Hệ thống tự động phát hiện vật thể trong ảnh, cho phép người dùng **chọn các đối tượng cần xóa** (theo từng ID hoặc theo nhãn lớp) và tự động tái tạo phần nền bị khuyết một cách tự nhiên, đồng thời bảo toàn nguyên vẹn độ sắc nét của vùng nền gốc xung quanh.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.4-ee4c2c)
![YOLO](https://img.shields.io/badge/Detection-YOLO11-00b4d8)
![SAM 2](https://img.shields.io/badge/Segmentation-SAM%202.1-0078d4)
![LaMa](https://img.shields.io/badge/Inpainting-LaMa-2ea44f)

---

## 1. Mô tả dự án

Thay vì yêu cầu người dùng phải tô chọn hoặc chấm điểm thủ công từng đối tượng, dự án xây dựng một **pipeline thị giác máy tính tự động hóa 4 giai đoạn (End-to-End)**:

1. **Phát hiện vật thể tự động (Object Detection — YOLO11):** Quét toàn bộ bức ảnh, nhận diện danh sách đối tượng kèm nhãn lớp (`person`, `car`, `backpack`...), độ tin cậy và khung bao (`Bounding Box`).
2. **Tách mặt nạ chính xác từng pixel (Box-to-Mask Segmentation — SAM 2.1):** Chuyển khung bao của các vật thể được người dùng chọn thành đường viền mặt nạ bám sát vật thể, hỗ trợ kết hợp thêm cọ vẽ thủ công (**Hybrid Mask**) để bao phủ bóng đổ.
3. **Xử lý hậu kỳ mặt nạ (Mask Post-Processing — OpenCV):** Giãn nở vùng mặt nạ để loại bỏ viền lem (halo) và tạo mặt nạ chuyển tiếp mềm (`blend_alpha`).
4. **Khôi phục nền độ phân giải cao (High-Res ROI Inpainting — LaMa):** Cắt cục bộ vùng chứa vật thể kèm lề ngữ cảnh (`ROI Cropping`) ở độ phân giải gốc để tái tạo kết cấu nền sắc nét và hòa trộn mượt vào ảnh ban đầu.

---

## 2. Kiến thức và Kỹ thuật cốt lõi

### Kết hợp Object Detection (YOLO11) và Promptable Segmentation (SAM 2.1)
* **Tự động hóa khâu chọn đối tượng:** `ObjectDetector` phát hiện toàn bộ vật thể và gán ID trực quan (`#1 person`, `#2 backpack`...), cho phép xóa đơn lẻ từng đối tượng hoặc xóa hàng loạt theo nhãn lớp.
* **Chuyển đổi Bounding Box sang Pixel Mask:** SAM 2.1 mã hóa đặc trưng ảnh một lần (`set_image`) và dùng `predict_boxes()` để biến khung chữ nhật của YOLO thành mặt nạ nhị phân bám sát hình dáng vật thể.
* **Hybrid Mask & Quản lý trạng thái (Undo/Redo):** `ObjectRemovalEngine` gộp mặt nạ tự động của SAM 2 với lớp mặt nạ cọ vẽ thủ công (`brush_mask`) để xử lý triệt để bóng đổ trên mặt đất/tường, kèm đầy đủ ngăn xếp hoàn tác (`Undo / Redo`).

### Hậu kỳ mặt nạ bằng Hình thái học & Làm mềm biên (OpenCV)
* **Morphological Dilation:** Sử dụng nhân hình elip (`cv2.MORPH_ELLIPSE`) mở rộng mặt nạ ra ngoài biên vật thể vài pixel nhằm triệt tiêu hoàn toàn viền màu áo/tóc còn sót lại.
* **Gaussian Feathering & Alpha Blending:** Tạo bản đồ trọng số liên tục `blend_alpha` trong dải `[0.0, 1.0]` để pha trộn vùng khôi phục vào ảnh gốc: giữ nguyên **100% pixel sắc nét** ở vùng nền ngoài mặt nạ (`alpha = 0.0`) và chuyển tiếp mượt tại vùng ranh giới.

### Bảo toàn độ nét ảnh 2K/4K bằng ROI Cropping (LaMa)
* **Cắt vùng cục bộ kèm lề ngữ cảnh (`_compute_roi_box`):** Thay vì thu nhỏ toàn bộ ảnh độ phân giải cao về `1280 px` (gây mờ kết cấu khi phóng to lại), hệ thống chỉ cắt khung bao quanh vật thể mở rộng thêm `1.5x` vùng ngữ cảnh xung quanh để đưa vào mạng **LaMa** (Fast Fourier Convolutions) ở mật độ điểm ảnh gốc.

---

## 3. Mô hình và Công nghệ sử dụng

| Thành phần | Mô hình / Thư viện | Vai trò trong hệ thống |
| :--- | :--- | :--- |
| **Deep Learning Framework** | PyTorch (CUDA 12.4 / CPU) | Nền tảng suy luận toàn bộ mô hình |
| **Object Detection** | **YOLO11** (`yolo11n.pt` / `ultralytics`) | Phát hiện tự động vật thể, nhãn lớp và tọa độ Bounding Box |
| **Instance Segmentation** | **SAM 2.1** (`sam2.1_hiera_tiny.pt`) | Chuyển Bounding Box thành mặt nạ nhị phân chi tiết từng pixel |
| **Mask Processing** | OpenCV (`cv2`), NumPy | Giãn nở hình thái học, lọc Gaussian và hòa trộn biên mềm |
| **Background Inpainting** | **LaMa** (`simple-lama-inpainting`) | Khôi phục cấu trúc và họa tiết nền tại vùng khuyết |
| **Quantitative Evaluation** | `scikit-image`, `lpips`, `pandas` | Đánh giá định lượng bằng PSNR, SSIM, LPIPS và xuất báo cáo CSV |
| **Web Deployment (Giai đoạn 3)** | FastAPI, Gradio | Đóng gói REST API và giao diện web tương tác |

---

## 4. Cấu trúc thư mục dự án

```text
interactive-object-removal/
├── assets/
│   ├── benchmark_results.csv       # Kết quả đo định lượng chi tiết từng ảnh (Tuần 2)
│   ├── week2_benchmark_chart.png   # Biểu đồ so sánh Full-Resize vs ROI Cropping
│   └── detect_and_remove_demo.png  # Ảnh minh họa luồng Auto-Detect -> Mask -> Inpaint
├── data/
│   ├── raw_images/                 # Ảnh thực tế đa bối cảnh để kiểm thử trực quan
│   └── benchmark/                  # Tập ảnh độ phân giải cao phục vụ đo PSNR/SSIM/LPIPS
├── notebooks/
│   ├── 01_prototype_pipeline.ipynb # Thử nghiệm pipeline cơ bản
│   └── 02_highres_and_benchmark.ipynb # Kiểm thử ROI Cropping 4K, Hybrid Mask & Benchmark
├── src/
│   ├── __init__.py
│   ├── detector.py                 # Module phát hiện vật thể tự động YOLO11 (ObjectDetector)
│   ├── segmentor.py                # Module tách mặt nạ SAM 2.1 hỗ trợ Box & Point Prompt
│   ├── mask_processor.py           # Module hậu kỳ mặt nạ OpenCV (Dilation & Alpha Feathering)
│   ├── inpainter.py                # Module khôi phục nền LaMa & High-Res ROI Cropping
│   ├── engine.py                   # Bộ điều phối trung tâm (Detect -> Select -> Hybrid Mask -> Remove)
│   └── evaluator.py                # Bộ đánh giá định lượng PSNR, SSIM, LPIPS
├── tests/
│   ├── batch_visual_test.py        # Công cụ kiểm thử trực quan hàng loạt
│   └── test_week1_week2_master.py  # Bộ kiểm thử tự động toàn diện Tuần 1 & Tuần 2
├── weights/                        # Chứa trọng số mô hình (được loại trừ khỏi Git)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Hướng dẫn cài đặt và sử dụng

### Bước 1: Tạo môi trường ảo và cài đặt thư viện
```bash
git clone [https://github.com/anoghnmhin/interactive-object-removal.git](https://github.com/anoghnmhin/interactive-object-removal.git)
cd interactive-object-removal

python -m venv .venv
# Kích hoạt trên Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# Cài đặt PyTorch CUDA 12.4 trước, sau đó cài requirements.txt:
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
```

### Bước 2: Chuẩn bị trọng số mô hình
* Đặt `sam2.1_hiera_tiny.pt` vào thư mục `weights/`.
* Trọng số `yolo11n.pt` (vào `weights/`) và `big-lama.pt` (vào cache hệ thống) sẽ tự động tải về ở lần chạy đầu tiên.

### Bước 3: Chạy kiểm thử và Benchmark
```bash
# 1. Chạy bộ kiểm thử tự động toàn bộ module Tuần 1 & Tuần 2:
python tests/test_week1_week2_master.py

# 2. Chạy đánh giá định lượng PSNR, SSIM, LPIPS trên tập ảnh benchmark:
python -m src.evaluator --image-dir data/benchmark --output-csv assets/benchmark_results.csv
```

---

## 6. Lộ trình triển khai (Roadmap)

### Giai đoạn 1 — Core Prototype Pipeline *(Đã hoàn thành)*
- [x] Khởi tạo kiến trúc module hóa (`segmentor.py`, `mask_processor.py`, `inpainter.py`).
- [x] Xây dựng luồng tách mặt nạ SAM 2.1, giãn nở/làm mềm biên OpenCV và khôi phục nền LaMa.

### Giai đoạn 2 — Auto-Detection, High-Res Blending & Quantitative Benchmark *(Đã hoàn thành)*
- [x] Tích hợp **YOLO11 (`src/detector.py`)** tự động nhận diện vật thể trong ảnh và kết nối trực tiếp vào SAM 2.1 (`predict_boxes`).
- [x] Nâng cấp **High-Res ROI Cropping (`src/inpainter.py`)** giữ nguyên độ nét nền gốc cho ảnh phân giải cao (2K/4K).
- [x] Xây dựng **Unified Engine (`src/engine.py`)** hỗ trợ chọn theo ID/nhãn vật thể, kết hợp cọ vẽ bóng đổ (**Hybrid Mask**) và hoàn tác (**Undo/Redo**).
- [x] Hoàn thiện module đánh giá định lượng **`src/evaluator.py`** (PSNR, SSIM, LPIPS) và bộ kiểm thử tự động `tests/test_week1_week2_master.py`.

### Giai đoạn 3 — Xây dựng Web App & REST API *(Tiếp theo)*
- [ ] Xây dựng giao diện web tương tác bằng **Gradio**: tải ảnh lên → xem danh sách vật thể tự động detect → tick chọn vật thể cần xóa (kèm cọ vẽ bổ sung) → so sánh Trước/Sau và tải ảnh gốc.
- [ ] Đóng gói backend **FastAPI** phục vụ triển khai thực tế.

### Giai đoạn 4 — Nâng cấp chất lượng tái tạo nền *(Kế hoạch tối ưu)*
- [ ] Nâng cấp trọng số lên `yolo11m` / `sam2.1_hiera_large` để tăng độ chính xác tách biên trên vật thể phức tạp.
- [ ] Tích hợp thêm tùy chọn mô hình inpainting nền tảng **Diffusion / ControlNet** cho các vùng khuyết lớn nằm đè lên kiến trúc chi tiết.