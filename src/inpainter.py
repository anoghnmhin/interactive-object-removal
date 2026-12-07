from dataclasses import dataclass
import time
import cv2
import numpy as np
from PIL import Image
import torch
from simple_lama_inpainting import SimpleLama


@dataclass
class InpaintResult:
    """Kết quả trả về sau bước khôi phục nền bằng LaMa."""

    raw_inpainted_rgb: np.ndarray               # Ảnh đầu ra sau khi ghép vùng tái tạo
    final_rgb: np.ndarray                       # Ảnh sau khi hòa trộn biên mượt với ảnh gốc
    elapsed_ms: float                           # Thời gian suy luận LaMa (mili-giây)
    roi_box: tuple[int, int, int, int] | None = None  # Tọa độ vùng cắt (x1, y1, x2, y2)


class BackgroundInpainter:
    """Bộ khôi phục nền ảnh sử dụng LaMa kết hợp kỹ thuật ROI Cropping cho ảnh độ phân giải cao."""

    def __init__(self, device: str | None = None) -> None:
        device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device_str)
        self.model = SimpleLama(device=self.device)

    @staticmethod
    def _alpha_blend(
        original_rgb: np.ndarray,
        inpainted_rgb: np.ndarray,
        blend_alpha: np.ndarray,
    ) -> np.ndarray:
        """Hòa trộn vùng nền tái tạo với ảnh gốc theo mặt nạ mềm (0.0 -> 1.0)."""
        alpha = np.clip(blend_alpha, 0.0, 1.0).astype(np.float32)
        if alpha.ndim == 2:
            alpha = alpha[:, :, np.newaxis]

        blended = (
            inpainted_rgb.astype(np.float32) * alpha
            + original_rgb.astype(np.float32) * (1.0 - alpha)
        )
        return np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def _compute_roi_box(
        mask: np.ndarray,
        context_ratio: float = 1.5,
        min_context_pad: int = 96,
    ) -> tuple[int, int, int, int] | None:
        """Tính tọa độ vùng cắt (x1, y1, x2, y2) bao quanh mặt nạ kèm lề ngữ cảnh."""
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None

        h, w = mask.shape[:2]
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1

        bw = x2 - x1
        bh = y2 - y1
        pad_x = max(min_context_pad, int(round(bw * context_ratio)))
        pad_y = max(min_context_pad, int(round(bh * context_ratio)))

        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(w, x2 + pad_x)
        ry2 = min(h, y2 + pad_y)
        return (rx1, ry1, rx2, ry2)

    def _run_lama_patch(
        self,
        patch_rgb: np.ndarray,
        patch_mask: np.ndarray,
        max_size: int | None = 1280,
    ) -> tuple[np.ndarray, float]:
        """Chạy suy luận LaMa trên một vùng ảnh (toàn ảnh hoặc vùng ROI)."""
        ph, pw = patch_rgb.shape[:2]

        if max_size is not None and max(ph, pw) > max_size:
            scale = max_size / float(max(ph, pw))
            proc_w = max(8, int(round(pw * scale)))
            proc_h = max(8, int(round(ph * scale)))
            img_input = cv2.resize(patch_rgb, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            mask_input = cv2.resize(patch_mask, (proc_w, proc_h), interpolation=cv2.INTER_NEAREST)
        else:
            img_input = patch_rgb
            mask_input = patch_mask

        pil_image = Image.fromarray(img_input)
        pil_mask = Image.fromarray(mask_input).convert("L")

        start = time.perf_counter()
        with torch.inference_mode():
            result_pil = self.model(pil_image, pil_mask)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        out_rgb = np.array(result_pil.convert("RGB"))
        if out_rgb.shape[:2] != (ph, pw):
            out_rgb = cv2.resize(out_rgb, (pw, ph), interpolation=cv2.INTER_CUBIC)

        return out_rgb, elapsed_ms

    def inpaint(
        self,
        image_rgb: np.ndarray,
        inpaint_mask: np.ndarray,
        blend_alpha: np.ndarray | None = None,
        max_size: int | None = 1280,
        use_roi_crop: bool = True,
        context_ratio: float = 1.5,
        min_context_pad: int = 96,
    ) -> InpaintResult:
        """
        Xóa vật thể và tái tạo nền tại các vùng có giá trị > 0 trong inpaint_mask.

        Args:
            image_rgb: Ảnh gốc RGB (H, W, 3), kiểu uint8.
            inpaint_mask: Mặt nạ nhị phân đã giãn nở (H, W), kiểu uint8 (0 và 255).
            blend_alpha: Mặt nạ mềm (H, W), float32 (0.0..1.0) để ghép biên mượt.
            max_size: Giới hạn cạnh lớn nhất đưa vào LaMa.
            use_roi_crop: Bật cắt vùng cục bộ quanh vật thể để bảo toàn độ nét ảnh 4K.
            context_ratio: Tỷ lệ mở rộng vùng ngữ cảnh xung quanh kích thước vật thể.
            min_context_pad: Số pixel lề tối thiểu quanh vật thể.
        """
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb phải có dạng (H, W, 3).")

        orig_h, orig_w = image_rgb.shape[:2]
        if inpaint_mask.shape[:2] != (orig_h, orig_w):
            raise ValueError("Kích thước inpaint_mask không khớp với ảnh gốc.")

        roi_box = (
            self._compute_roi_box(inpaint_mask, context_ratio=context_ratio, min_context_pad=min_context_pad)
            if use_roi_crop
            else (0, 0, orig_w, orig_h)
        )

        # Trường hợp mặt nạ rỗng hoàn toàn
        if roi_box is None:
            clean_copy = image_rgb.copy()
            return InpaintResult(
                raw_inpainted_rgb=clean_copy,
                final_rgb=clean_copy.copy(),
                elapsed_ms=0.0,
                roi_box=None,
            )

        rx1, ry1, rx2, ry2 = roi_box
        roi_img = image_rgb[ry1:ry2, rx1:rx2]
        roi_mask = inpaint_mask[ry1:ry2, rx1:rx2]

        roi_out, elapsed_ms = self._run_lama_patch(roi_img, roi_mask, max_size=max_size)

        raw_inpainted = image_rgb.copy()
        raw_inpainted[ry1:ry2, rx1:rx2] = roi_out

        if blend_alpha is not None:
            final_rgb = self._alpha_blend(image_rgb, raw_inpainted, blend_alpha)
        else:
            final_rgb = raw_inpainted.copy()

        return InpaintResult(
            raw_inpainted_rgb=raw_inpainted,
            final_rgb=final_rgb,
            elapsed_ms=elapsed_ms,
            roi_box=roi_box,
        )