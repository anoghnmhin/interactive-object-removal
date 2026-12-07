from copy import deepcopy
from dataclasses import dataclass
import cv2
import numpy as np

from src.detector import DetectedObject, ObjectDetector
from src.inpainter import BackgroundInpainter, InpaintResult
from src.mask_processor import ensure_binary_mask, merge_masks, refine_mask
from src.segmentor import InteractiveSegmentor


@dataclass
class SelectionState:
    """Lưu trạng thái lựa chọn vật thể để hỗ trợ Undo / Redo."""

    selected_obj_ids: list[int]
    point_coords: list[tuple[int, int]]
    point_labels: list[int]
    sam_mask: np.ndarray
    brush_mask: np.ndarray
    iou_score: float


class ObjectRemovalEngine:
    """
    Bộ điều phối trung tâm cho hệ thống Object Removal:
    - Tự động phát hiện vật thể trong ảnh bằng YOLO (ObjectDetector).
    - Chuyển các vật thể được chọn thành mặt nạ chi tiết từng pixel bằng SAM 2.
    - Hỗ trợ tô bổ sung bằng cọ vẽ (Hybrid Mask) để xóa bóng đổ kéo dài.
    - Khôi phục nền độ phân giải cao bằng OpenCV + LaMa ROI Cropping.
    """

    def __init__(
        self,
        sam_checkpoint: str = "weights/sam2.1_hiera_tiny.pt",
        sam_cfg: str = "configs/sam2.1/sam2.1_hiera_t.yaml",
        yolo_model: str = "weights/yolo11n.pt",
        device: str | None = None,
    ) -> None:
        self.segmentor = InteractiveSegmentor(
            checkpoint_path=sam_checkpoint,
            model_cfg=sam_cfg,
            device=device,
        )
        device_str = str(self.segmentor.device)
        self.detector = ObjectDetector(model_path=yolo_model, device=device_str)
        self.inpainter = BackgroundInpainter(device=device_str)

        self.original_image_rgb: np.ndarray | None = None
        self.current_image_rgb: np.ndarray | None = None
        self._image_history: list[np.ndarray] = []

        self.detections: list[DetectedObject] = []
        self.selected_obj_ids: list[int] = []
        self.point_coords: list[tuple[int, int]] = []
        self.point_labels: list[int] = []
        self.sam_mask: np.ndarray | None = None
        self.brush_mask: np.ndarray | None = None
        self.last_iou_score: float = 0.0

        self._undo_stack: list[SelectionState] = []
        self._redo_stack: list[SelectionState] = []

    def load_image(
        self,
        image_rgb: np.ndarray,
        auto_detect: bool = True,
        conf_threshold: float = 0.25,
    ) -> list[DetectedObject]:
        """Nạp ảnh mới, mã hóa SAM 2 và tự động detect danh sách vật thể."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Ảnh đầu vào phải ở định dạng RGB (H, W, 3).")

        self.original_image_rgb = image_rgb.copy()
        self.current_image_rgb = image_rgb.copy()
        self._image_history.clear()

        self.segmentor.set_image(self.current_image_rgb)
        self._reset_selection_buffers()

        if auto_detect:
            return self.detect_objects(conf_threshold=conf_threshold)
        self.detections = []
        return []

    def detect_objects(
        self,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_classes: list[str] | None = None,
    ) -> list[DetectedObject]:
        """Chạy lại bộ nhận diện vật thể trên ảnh hiện tại với ngưỡng tùy chỉnh."""
        self._ensure_loaded()
        assert self.current_image_rgb is not None
        self.detections = self.detector.detect(
            image_rgb=self.current_image_rgb,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            target_classes=target_classes,
        )
        return self.detections

    def _reset_selection_buffers(self) -> None:
        if self.current_image_rgb is None:
            return
        h, w = self.current_image_rgb.shape[:2]
        self.selected_obj_ids = []
        self.point_coords = []
        self.point_labels = []
        self.sam_mask = np.zeros((h, w), dtype=np.uint8)
        self.brush_mask = np.zeros((h, w), dtype=np.uint8)
        self.last_iou_score = 0.0
        self._undo_stack.clear()
        self._redo_stack.clear()

    def _snapshot_state(self) -> SelectionState:
        assert self.sam_mask is not None and self.brush_mask is not None
        return SelectionState(
            selected_obj_ids=deepcopy(self.selected_obj_ids),
            point_coords=deepcopy(self.point_coords),
            point_labels=deepcopy(self.point_labels),
            sam_mask=self.sam_mask.copy(),
            brush_mask=self.brush_mask.copy(),
            iou_score=self.last_iou_score,
        )

    def _restore_state(self, state: SelectionState) -> None:
        self.selected_obj_ids = deepcopy(state.selected_obj_ids)
        self.point_coords = deepcopy(state.point_coords)
        self.point_labels = deepcopy(state.point_labels)
        self.sam_mask = state.sam_mask.copy()
        self.brush_mask = state.brush_mask.copy()
        self.last_iou_score = state.iou_score

    def _ensure_loaded(self) -> None:
        if self.current_image_rgb is None or self.sam_mask is None or self.brush_mask is None:
            raise RuntimeError("Chưa nạp ảnh. Hãy gọi load_image(image_rgb) trước.")

    def select_objects(self, obj_ids: list[int]) -> tuple[np.ndarray, float]:
        """
        Chọn các vật thể theo danh sách obj_id đã detect và tách mặt nạ chi tiết bằng SAM 2.
        """
        self._ensure_loaded()
        assert self.current_image_rgb is not None
        h, w = self.current_image_rgb.shape[:2]

        self._undo_stack.append(self._snapshot_state())
        self._redo_stack.clear()

        id_map = {det.obj_id: det for det in self.detections}
        valid_ids = [oid for oid in obj_ids if oid in id_map]
        self.selected_obj_ids = valid_ids

        if not valid_ids:
            self.sam_mask = np.zeros((h, w), dtype=np.uint8)
            self.last_iou_score = 0.0
            return self.get_combined_mask(), 0.0

        bboxes = [id_map[oid].bbox for oid in valid_ids]
        self.sam_mask, scores = self.segmentor.predict_boxes(bboxes)
        self.last_iou_score = float(np.mean(scores)) if scores else 0.0
        return self.get_combined_mask(), self.last_iou_score

    def select_by_labels(self, labels: list[str]) -> tuple[np.ndarray, float]:
        """Chọn toàn bộ vật thể được detect thuộc các nhãn chỉ định (vd: ['person'])."""
        target_set = {lbl.strip().lower() for lbl in labels}
        matched_ids = [
            det.obj_id for det in self.detections if det.label.lower() in target_set
        ]
        return self.select_objects(matched_ids)

    def select_all_detected(self) -> tuple[np.ndarray, float]:
        """Chọn toàn bộ vật thể đã detect trong ảnh."""
        return self.select_objects([det.obj_id for det in self.detections])

    def add_click(self, x: int, y: int, label: int = 1) -> tuple[np.ndarray, float]:
        """Tùy chọn bổ sung điểm click tinh chỉnh thủ công cho SAM 2."""
        self._ensure_loaded()
        self._undo_stack.append(self._snapshot_state())
        self._redo_stack.clear()

        self.point_coords.append((int(x), int(y)))
        self.point_labels.append(int(label))
        self.sam_mask, self.last_iou_score = self.segmentor.predict_mask(
            self.point_coords, self.point_labels
        )
        return self.get_combined_mask(), self.last_iou_score

    def set_brush_mask(self, brush_mask: np.ndarray) -> np.ndarray:
        """Cập nhật mặt nạ cọ vẽ thủ công (dùng tô thêm bóng đổ của vật thể)."""
        self._ensure_loaded()
        assert self.current_image_rgb is not None
        binary_brush = ensure_binary_mask(brush_mask)
        if binary_brush.shape != self.current_image_rgb.shape[:2]:
            raise ValueError("Kích thước brush_mask không khớp với ảnh hiện tại.")

        self._undo_stack.append(self._snapshot_state())
        self._redo_stack.clear()
        self.brush_mask = binary_brush
        return self.get_combined_mask()

    def add_brush_stroke(
        self,
        center: tuple[int, int],
        radius: int = 20,
        erase: bool = False,
    ) -> np.ndarray:
        """Vẽ hoặc tẩy trực tiếp một nét cọ tròn lên lớp brush_mask."""
        self._ensure_loaded()
        assert self.brush_mask is not None
        self._undo_stack.append(self._snapshot_state())
        self._redo_stack.clear()

        fill_val = 0 if erase else 255
        cv2.circle(self.brush_mask, center, radius=max(1, radius), color=fill_val, thickness=-1)
        return self.get_combined_mask()

    def undo_selection(self) -> np.ndarray:
        """Hoàn tác thao tác chọn vật thể hoặc vẽ cọ gần nhất."""
        self._ensure_loaded()
        if not self._undo_stack:
            return self.get_combined_mask()
        self._redo_stack.append(self._snapshot_state())
        self._restore_state(self._undo_stack.pop())
        return self.get_combined_mask()

    def redo_selection(self) -> np.ndarray:
        """Khôi phục thao tác chọn vừa Undo."""
        self._ensure_loaded()
        if not self._redo_stack:
            return self.get_combined_mask()
        self._undo_stack.append(self._snapshot_state())
        self._restore_state(self._redo_stack.pop())
        return self.get_combined_mask()

    def clear_selection(self) -> np.ndarray:
        """Bỏ chọn toàn bộ vật thể và nét cọ trên ảnh hiện tại."""
        self._ensure_loaded()
        self._undo_stack.append(self._snapshot_state())
        self._redo_stack.clear()
        assert self.current_image_rgb is not None
        h, w = self.current_image_rgb.shape[:2]
        self.selected_obj_ids.clear()
        self.point_coords.clear()
        self.point_labels.clear()
        self.sam_mask = np.zeros((h, w), dtype=np.uint8)
        self.brush_mask = np.zeros((h, w), dtype=np.uint8)
        self.last_iou_score = 0.0
        return self.get_combined_mask()

    def get_combined_mask(self) -> np.ndarray:
        """Gộp mặt nạ SAM 2 và mặt nạ cọ vẽ thủ công thành Hybrid Mask."""
        self._ensure_loaded()
        assert self.sam_mask is not None and self.brush_mask is not None
        return merge_masks(self.sam_mask, self.brush_mask)

    def get_annotated_preview(self, show_mask_overlay: bool = True) -> np.ndarray:
        """Tạo ảnh xem trước gồm khung detect vật thể + lớp phủ màu vùng đang chọn."""
        self._ensure_loaded()
        assert self.current_image_rgb is not None
        preview = self.current_image_rgb.copy()

        if show_mask_overlay:
            mask = self.get_combined_mask()
            if np.any(mask > 0):
                red_layer = np.zeros_like(preview)
                red_layer[:, :, 0] = 255
                m = mask > 0
                preview[m] = (
                    preview[m].astype(np.float32) * 0.55 + red_layer[m].astype(np.float32) * 0.45
                ).astype(np.uint8)

        return self.detector.draw_detections(
            preview,
            self.detections,
            selected_ids=self.selected_obj_ids,
        )

    def remove_object(
        self,
        dilate_kernel: int = 11,
        blur_kernel: int = 11,
        use_roi_crop: bool = True,
        max_size: int = 1280,
        commit_to_canvas: bool = True,
        redetect_after_remove: bool = True,
    ) -> InpaintResult:
        """Thực thi xóa các vật thể đã chọn và khôi phục nền bằng OpenCV + LaMa."""
        self._ensure_loaded()
        assert self.current_image_rgb is not None

        combined_mask = self.get_combined_mask()
        refined = refine_mask(
            raw_mask=combined_mask,
            dilate_kernel=dilate_kernel,
            blur_kernel=blur_kernel,
        )

        result = self.inpainter.inpaint(
            image_rgb=self.current_image_rgb,
            inpaint_mask=refined.inpaint_mask,
            blend_alpha=refined.blend_alpha,
            max_size=max_size,
            use_roi_crop=use_roi_crop,
        )

        if commit_to_canvas and np.any(combined_mask > 0):
            self._image_history.append(self.current_image_rgb.copy())
            self.current_image_rgb = result.final_rgb.copy()
            self.segmentor.set_image(self.current_image_rgb)
            self._reset_selection_buffers()
            if redetect_after_remove:
                self.detect_objects()

        return result

    def undo_removal(self) -> np.ndarray:
        """Khôi phục ảnh trước lần xóa gần nhất."""
        self._ensure_loaded()
        assert self.current_image_rgb is not None
        if not self._image_history:
            return self.current_image_rgb.copy()

        self.current_image_rgb = self._image_history.pop()
        self.segmentor.set_image(self.current_image_rgb)
        self._reset_selection_buffers()
        self.detect_objects()
        return self.current_image_rgb.copy()