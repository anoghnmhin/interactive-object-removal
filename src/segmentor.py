from pathlib import Path
from typing import Sequence, Tuple
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


class InteractiveSegmentor:
    """Bộ tách vật thể tương tác sử dụng SAM 2 dựa trên tọa độ điểm click."""

    def __init__(
        self,
        checkpoint_path: str = "weights/sam2.1_hiera_tiny.pt",
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_t.yaml",
        device: str | None = None,
    ) -> None:
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(
                f"Không tìm thấy file trọng số tại '{checkpoint_path}'. "
                "Hãy tải sam2.1_hiera_tiny.pt vào thư mục weights/ trước."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sam2_model = build_sam2(model_cfg, checkpoint_path, device=self.device)
        self.predictor = SAM2ImagePredictor(sam2_model)
        self._has_image = False

    def set_image(self, image_rgb: np.ndarray) -> None:
        """Mã hóa ảnh gốc (chỉ cần gọi 1 lần cho mỗi ảnh mới)."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Ảnh đầu vào phải có định dạng RGB với shape (H, W, 3).")

        with torch.inference_mode():
            self.predictor.set_image(image_rgb)
        self._has_image = True

    def predict_mask(
        self,
        point_coords: Sequence[Tuple[int, int]],
        point_labels: Sequence[int],
        multimask_output: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        Sinh mặt nạ nhị phân (Binary Mask) từ danh sách điểm chọn.

        Args:
            point_coords: Danh sách tọa độ [(x1, y1), (x2, y2), ...] theo hệ pixel.
            point_labels: Danh sách nhãn tương ứng (1 = chọn vật thể, 0 = loại trừ vùng nền).
            multimask_output: Sinh 3 ứng viên mask và chọn mask có điểm tin cậy cao nhất.

        Returns:
            binary_mask: Mảng numpy uint8 shape (H, W), giá trị 255 (vật thể) và 0 (nền).
            best_score: Độ tự tin (IoU dự đoán) của mặt nạ được chọn.
        """
        if not self._has_image:
            raise RuntimeError("Cần gọi hàm set_image(image_rgb) trước khi gọi predict_mask().")

        if len(point_coords) == 0 or len(point_coords) != len(point_labels):
            raise ValueError("point_coords và point_labels phải khác rỗng và có cùng độ dài.")

        coords_np = np.array(point_coords, dtype=np.float32)
        labels_np = np.array(point_labels, dtype=np.int32)

        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=coords_np,
                point_labels=labels_np,
                multimask_output=multimask_output,
            )

        # Chọn mặt nạ có điểm đánh giá cao nhất trong các ứng viên
        best_idx = int(np.argmax(scores))
        best_mask = masks[best_idx]
        best_score = float(scores[best_idx])

        # Chuẩn hóa về Binary Mask chuẩn OpenCV (0 và 255, kiểu uint8)
        binary_mask = (best_mask > 0).astype(np.uint8) * 255
        return binary_mask, best_score


def segment_object_from_clicks(
    image_rgb: np.ndarray,
    point_coords: Sequence[Tuple[int, int]],
    point_labels: Sequence[int],
    checkpoint_path: str = "weights/sam2.1_hiera_tiny.pt",
) -> np.ndarray:
    """Hàm tiện ích chạy trọn gói 1 lần để lấy Binary Mask."""
    segmentor = InteractiveSegmentor(checkpoint_path=checkpoint_path)
    segmentor.set_image(image_rgb)
    binary_mask, _ = segmentor.predict_mask(point_coords, point_labels)
    return binary_mask