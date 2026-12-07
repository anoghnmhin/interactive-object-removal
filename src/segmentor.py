from pathlib import Path
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


class InteractiveSegmentor:
    """Bộ tách mặt nạ vật thể sử dụng SAM 2 (hỗ trợ cả Bounding Box lẫn Point Prompt)."""

    def __init__(
        self,
        checkpoint_path: str = "weights/sam2.1_hiera_tiny.pt",
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_t.yaml",
        device: str | None = None,
    ) -> None:
        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"Không tìm thấy trọng số SAM 2 tại: {ckpt}")

        device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device_str)

        sam2_model = build_sam2(model_cfg, str(ckpt), device=self.device)
        self.predictor = SAM2ImagePredictor(sam2_model)
        self._image_shape: tuple[int, int] | None = None

    def set_image(self, image_rgb: np.ndarray) -> None:
        """Mã hóa đặc trưng ảnh gốc (chỉ chạy 1 lần cho mỗi ảnh)."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb phải có định dạng (H, W, 3).")
        self._image_shape = image_rgb.shape[:2]
        with torch.inference_mode():
            self.predictor.set_image(image_rgb)

    def predict_mask(
        self,
        point_coords: list[tuple[int, int]],
        point_labels: list[int],
    ) -> tuple[np.ndarray, float]:
        """Tách mặt nạ nhị phân từ danh sách tọa độ điểm click."""
        if self._image_shape is None:
            raise RuntimeError("Chưa nạp ảnh. Hãy gọi set_image() trước.")

        coords_np = np.array(point_coords, dtype=np.float32)
        labels_np = np.array(point_labels, dtype=np.int32)

        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=coords_np,
                point_labels=labels_np,
                multimask_output=True,
            )

        best_idx = int(np.argmax(scores))
        binary_mask = (masks[best_idx] > 0).astype(np.uint8) * 255
        return binary_mask, float(scores[best_idx])

    def predict_box(
        self,
        bbox: tuple[int, int, int, int] | list[int],
    ) -> tuple[np.ndarray, float]:
        """Tách mặt nạ nhị phân bám sát vật thể bên trong khung bao (x1, y1, x2, y2)."""
        if self._image_shape is None:
            raise RuntimeError("Chưa nạp ảnh. Hãy gọi set_image() trước.")

        box_np = np.array(bbox, dtype=np.float32)
        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                box=box_np,
                multimask_output=False,
            )

        binary_mask = (masks[0] > 0).astype(np.uint8) * 255
        return binary_mask, float(scores[0])

    def predict_boxes(
        self,
        bboxes: list[tuple[int, int, int, int]],
    ) -> tuple[np.ndarray, list[float]]:
        """Tách và gộp mặt nạ của nhiều vật thể được chọn từ danh sách Bounding Box."""
        if self._image_shape is None:
            raise RuntimeError("Chưa nạp ảnh. Hãy gọi set_image() trước.")

        h, w = self._image_shape
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        iou_scores: list[float] = []

        for bbox in bboxes:
            mask, score = self.predict_box(bbox)
            combined_mask = np.maximum(combined_mask, mask)
            iou_scores.append(score)

        return combined_mask, iou_scores