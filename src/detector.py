from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class DetectedObject:
    """Thông tin một vật thể được phát hiện trong ảnh."""

    obj_id: int                         # Số thứ tự hiển thị (1, 2, 3...)
    class_id: int                       # ID lớp trong tập COCO
    label: str                          # Tên lớp (person, car, backpack...)
    confidence: float                   # Độ tin cậy (0.0 -> 1.0)
    bbox: tuple[int, int, int, int]     # Tọa độ khung bao (x1, y1, x2, y2)

    @property
    def display_name(self) -> str:
        return f"#{self.obj_id} {self.label} ({self.confidence:.2f})"


class ObjectDetector:
    """Bộ phát hiện vật thể tự động sử dụng YOLO."""

    def __init__(
        self,
        model_path: str = "weights/yolo11n.pt",
        device: str | None = None,
    ) -> None:
        weights_file = Path(model_path)
        weights_file.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(str(weights_file))
        self.device = device

    def detect(
        self,
        image_rgb: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_classes: list[str] | None = None,
    ) -> list[DetectedObject]:
        """
        Phát hiện tất cả vật thể trong ảnh RGB và sắp xếp từ trái qua phải.

        Args:
            image_rgb: Ảnh đầu vào định dạng RGB (H, W, 3).
            conf_threshold: Ngưỡng độ tin cậy tối thiểu.
            iou_threshold: Ngưỡng NMS loại bỏ khung trùng lặp.
            target_classes: Danh sách tên lớp muốn lọc (vd: ["person", "car"]). None = lấy tất cả.
        """
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb phải có định dạng (H, W, 3).")

        h, w = image_rgb.shape[:2]
        # Ultralytics nhận mảng NumPy theo chuẩn BGR của OpenCV
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            source=image_bgr,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False,
        )

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        names_map = results[0].names

        allowed = {c.strip().lower() for c in target_classes} if target_classes else None

        raw_items: list[tuple[int, str, float, tuple[int, int, int, int]]] = []
        for box, conf, cls_id in zip(boxes_xyxy, confs, cls_ids):
            label = str(names_map[int(cls_id)])
            if allowed is not None and label.lower() not in allowed:
                continue

            x1 = max(0, int(round(box[0])))
            y1 = max(0, int(round(box[1])))
            x2 = min(w, int(round(box[2])))
            y2 = min(h, int(round(box[3])))
            if x2 <= x1 or y2 <= y1:
                continue

            raw_items.append((int(cls_id), label, float(conf), (x1, y1, x2, y2)))

        # Sắp xếp vật thể theo tọa độ X từ trái sang phải cho trực quan
        raw_items.sort(key=lambda item: (item[3][0], item[3][1]))

        detections = [
            DetectedObject(
                obj_id=idx,
                class_id=cls_id,
                label=label,
                confidence=conf,
                bbox=bbox,
            )
            for idx, (cls_id, label, conf, bbox) in enumerate(raw_items, start=1)
        ]
        return detections

    @staticmethod
    def draw_detections(
        image_rgb: np.ndarray,
        detections: list[DetectedObject],
        selected_ids: set[int] | list[int] | None = None,
    ) -> np.ndarray:
        """Vẽ khung nhận diện và nhãn ID lên ảnh (đỏ cam cho vật thể được chọn, xanh cho vật thể khác)."""
        canvas = image_rgb.copy()
        h, w = canvas.shape[:2]
        selected_set = set(selected_ids) if selected_ids is not None else set()

        thickness = max(2, min(h, w) // 350)
        font_scale = max(0.5, min(h, w) / 1400.0)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            is_selected = det.obj_id in selected_set
            color = (255, 65, 54) if is_selected else (46, 204, 113)
            box_thick = thickness + 2 if is_selected else thickness

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick)

            tag = f"#{det.obj_id} {det.label} {det.confidence:.2f}"
            (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            label_y1 = max(0, y1 - th - baseline - 6)
            label_y2 = max(th + baseline + 6, y1)

            cv2.rectangle(canvas, (x1, label_y1), (x1 + tw + 8, label_y2), color, -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 4, label_y2 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas