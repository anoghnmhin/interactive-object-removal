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

    raw_inpainted_rgb: np.ndarray  # Ảnh đầu ra trực tiếp từ LaMa
    final_rgb: np.ndarray          # Ảnh sau khi hòa trộn biên mượt với ảnh gốc
    elapsed_ms: float              # Thời gian suy luận (mili-giây)


class BackgroundInpainter:
    """Bộ khôi phục nền ảnh sử dụng mô hình LaMa (Large Mask Inpainting)."""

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

    def inpaint(
        self,
        image_rgb: np.ndarray,
        inpaint_mask: np.ndarray,
        blend_alpha: np.ndarray | None = None,
        max_size: int | None = 1280,
    ) -> InpaintResult:
        """
        Xóa vật thể và tái tạo nền tại các vùng có giá trị > 0 trong inpaint_mask.

        Args:
            image_rgb: Ảnh gốc RGB (H, W, 3), kiểu uint8.
            inpaint_mask: Mặt nạ nhị phân đã giãn nở (H, W), kiểu uint8 (0 và 255).
            blend_alpha: Mặt nạ mềm (H, W), float32 (0.0..1.0) để ghép biên mượt.
            max_size: Giới hạn cạnh lớn nhất đưa vào LaMa để tránh tràn VRAM/RAM với ảnh 4K.
        """
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb phải có dạng (H, W, 3).")

        orig_h, orig_w = image_rgb.shape[:2]
        if inpaint_mask.shape[:2] != (orig_h, orig_w):
            raise ValueError("Kích thước inpaint_mask không khớp với ảnh gốc.")

        # Thu nhỏ tạm thời nếu ảnh gốc quá lớn (tránh tràn bộ nhớ GPU/CPU)
        scale = 1.0
        if max_size is not None and max(orig_h, orig_w) > max_size:
            scale = max_size / float(max(orig_h, orig_w))
            proc_w = max(8, int(round(orig_w * scale)))
            proc_h = max(8, int(round(orig_h * scale)))
            img_input = cv2.resize(image_rgb, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            mask_input = cv2.resize(inpaint_mask, (proc_w, proc_h), interpolation=cv2.INTER_NEAREST)
        else:
            img_input = image_rgb
            mask_input = inpaint_mask

        # Chuyển sang chuẩn PIL Image (RGB cho ảnh, 'L' cho mask)
        pil_image = Image.fromarray(img_input)
        pil_mask = Image.fromarray(mask_input).convert("L")

        start = time.perf_counter()
        with torch.inference_mode():
            result_pil = self.model(pil_image, pil_mask)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        inpainted_rgb = np.array(result_pil.convert("RGB"))

        # Đưa kết quả về đúng kích thước ảnh gốc (xử lý cả padding bội số 8 của LaMa nếu có)
        if inpainted_rgb.shape[:2] != (orig_h, orig_w):
            inpainted_rgb = cv2.resize(
                inpainted_rgb, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC
            )

        # Hòa trộn biên mượt để bảo toàn 100% chi tiết sắc nét của vùng nền không bị xóa
        if blend_alpha is not None:
            final_rgb = self._alpha_blend(image_rgb, inpainted_rgb, blend_alpha)
        else:
            final_rgb = inpainted_rgb.copy()

        return InpaintResult(
            raw_inpainted_rgb=inpainted_rgb,
            final_rgb=final_rgb,
            elapsed_ms=elapsed_ms,
        )