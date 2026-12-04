from dataclasses import dataclass
from typing import Literal
import cv2
import numpy as np


@dataclass
class RefinedMaskResult:
    """Kết quả sau bước hậu kỳ mặt nạ."""

    inpaint_mask: np.ndarray  # Binary mask (uint8: 0 hoặc 255) đưa trực tiếp vào LaMa
    blend_mask: np.ndarray    # Soft mask đã làm mờ viền (uint8: 0..255) dùng để quan sát
    blend_alpha: np.ndarray   # Alpha mask chuẩn hóa (float32: 0.0..1.0) dùng ghép ảnh mượt


def ensure_binary_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Đảm bảo mặt nạ là mảng 2D kiểu uint8 chỉ chứa giá trị 0 và 255."""
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    return np.where(mask > threshold, 255, 0).astype(np.uint8)


def _get_odd_kernel(size: int) -> int:
    """Ép kích thước kernel về số lẻ dương hợp lệ cho OpenCV."""
    if size <= 0:
        return 0
    return size if size % 2 == 1 else size + 1


def close_mask_holes(binary_mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Vá các lỗ thủng li ti bên trong vùng vật thể (ví dụ khe hở trên quần áo/phụ kiện)."""
    k = _get_odd_kernel(kernel_size)
    if k == 0:
        return binary_mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)


def dilate_mask(
    binary_mask: np.ndarray,
    kernel_size: int = 11,
    iterations: int = 1,
    shape: Literal["ellipse", "rect"] = "ellipse",
) -> np.ndarray:
    """
    Giãn nở hình thái học (cv2.dilate) để mở rộng mặt nạ ra ngoài đường biên vật thể,
    bao trọn phần viền mờ (anti-aliasing) và bóng đổ sát chân.
    """
    k = _get_odd_kernel(kernel_size)
    if k == 0 or iterations <= 0:
        return binary_mask.copy()

    morph_shape = cv2.MORPH_ELLIPSE if shape == "ellipse" else cv2.MORPH_RECT
    kernel = cv2.getStructuringElement(morph_shape, (k, k))
    return cv2.dilate(binary_mask, kernel, iterations=iterations)


def feather_mask(binary_mask: np.ndarray, blur_kernel_size: int = 11) -> np.ndarray:
    """Làm mềm đường biên mặt nạ bằng Gaussian Blur để tránh lộ ranh giới khi ghép ảnh."""
    k = _get_odd_kernel(blur_kernel_size)
    if k == 0:
        return binary_mask.copy()
    return cv2.GaussianBlur(binary_mask, (k, k), sigmaX=0)


def merge_masks(primary_mask: np.ndarray, extra_mask: np.ndarray | None = None) -> np.ndarray:
    """Gộp mặt nạ SAM 2 với mặt nạ vẽ tay bằng cọ (dùng cho bóng đổ kéo dài ở Tuần 2–3)."""
    base = ensure_binary_mask(primary_mask)
    if extra_mask is None:
        return base
    extra = ensure_binary_mask(extra_mask)
    if base.shape != extra.shape:
        raise ValueError(f"Kích thước 2 mặt nạ không khớp: {base.shape} vs {extra.shape}")
    return cv2.bitwise_or(base, extra)


def refine_mask(
    raw_mask: np.ndarray,
    dilate_kernel: int = 11,
    dilate_iterations: int = 1,
    blur_kernel: int = 11,
    close_holes_kernel: int = 5,
    extra_brush_mask: np.ndarray | None = None,
) -> RefinedMaskResult:
    """
    Pipeline hậu kỳ mặt nạ hoàn chỉnh:
    1. Chuẩn hóa & gộp mask thủ công (nếu có).
    2. Vá lỗ thủng nhỏ bên trong vật thể.
    3. Giãn nở mask bằng cv2.dilate (kernel 7x7 hoặc 11x11).
    4. Tạo mask làm mềm viền bằng cv2.GaussianBlur cho bước hòa trộn ảnh.
    """
    merged = merge_masks(raw_mask, extra_brush_mask)
    closed = close_mask_holes(merged, kernel_size=close_holes_kernel)

    # Mặt nạ cứng sau giãn nở: đưa vào LaMa để xóa sạch phần viền mờ & bóng sát chân
    inpaint_mask = dilate_mask(
        closed,
        kernel_size=dilate_kernel,
        iterations=dilate_iterations,
        shape="ellipse",
    )

    # Mặt nạ mềm: mở rộng thêm biên chuyển mượt để ghép phần nền mới vào ảnh gốc
    blend_mask = feather_mask(inpaint_mask, blur_kernel_size=blur_kernel)
    blend_alpha = blend_mask.astype(np.float32) / 255.0

    return RefinedMaskResult(
        inpaint_mask=inpaint_mask,
        blend_mask=blend_mask,
        blend_alpha=blend_alpha,
    )