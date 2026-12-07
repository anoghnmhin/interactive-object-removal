from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import cv2
import lpips
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from tqdm import tqdm

from src.inpainter import BackgroundInpainter
from src.mask_processor import refine_mask


VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SampleMetrics:
    """Chỉ số định lượng của một ảnh cho một chế độ suy luận."""

    image_name: str
    width: int
    height: int
    mode: str
    mask_area_pct: float
    psnr_full: float
    ssim_full: float
    psnr_roi: float
    ssim_roi: float
    lpips_roi: float
    elapsed_ms: float


def generate_irregular_mask(
    height: int,
    width: int,
    min_strokes: int = 2,
    max_strokes: int = 6,
    target_area_range: tuple[float, float] = (0.04, 0.16),
    seed: int | None = None,
) -> np.ndarray:
    """
    Sinh mặt nạ nhị phân ngẫu nhiên (irregular free-form mask) mô phỏng vùng vật thể
    hoặc nét cọ người dùng với tỷ lệ diện tích kiểm soát được.
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros((height, width), dtype=np.uint8)
    total_pixels = float(height * width)
    min_ratio, max_ratio = target_area_range

    min_dim = min(height, width)
    brush_min = max(12, int(min_dim * 0.035))
    brush_max = max(brush_min + 4, int(min_dim * 0.11))

    # Neo tâm ngẫu nhiên ở vùng trung tâm ảnh để mô phỏng vật thể thực tế
    cx = int(rng.integers(int(width * 0.2), max(int(width * 0.8), int(width * 0.2) + 1)))
    cy = int(rng.integers(int(height * 0.2), max(int(height * 0.8), int(height * 0.2) + 1)))

    num_strokes = int(rng.integers(min_strokes, max_strokes + 1))
    spread_x = max(20, int(width * 0.22))
    spread_y = max(20, int(height * 0.22))

    for _ in range(num_strokes * 3):
        num_vertices = int(rng.integers(3, 7))
        points = []
        px, py = cx, cy
        for _ in range(num_vertices):
            dx = int(rng.integers(-spread_x, spread_x + 1))
            dy = int(rng.integers(-spread_y, spread_y + 1))
            px = int(np.clip(px + dx, 0, width - 1))
            py = int(np.clip(py + dy, 0, height - 1))
            points.append((px, py))

        thickness = int(rng.integers(brush_min, brush_max + 1))
        for i in range(len(points) - 1):
            cv2.line(mask, points[i], points[i + 1], color=255, thickness=thickness)
            cv2.circle(mask, points[i], radius=thickness // 2, color=255, thickness=-1)
        cv2.circle(mask, points[-1], radius=thickness // 2, color=255, thickness=-1)

        area_ratio = float(np.count_nonzero(mask)) / total_pixels
        if area_ratio >= min_ratio:
            if area_ratio <= max_ratio:
                break
            # Nếu vượt ngưỡng diện tích tối đa, thu nhỏ mặt nạ nhẹ bằng phép co (erode)
            erode_k = max(3, int(min_dim * 0.02) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
            mask = cv2.erode(mask, kernel, iterations=1)
            break

    # Đảm bảo mặt nạ không bị rỗng
    if not np.any(mask > 0):
        r = max(16, int(min_dim * 0.08))
        cv2.circle(mask, (width // 2, height // 2), radius=r, color=255, thickness=-1)

    return mask


class InpaintingEvaluator:
    """Bộ đánh giá định lượng PSNR, SSIM, LPIPS và độ trễ cho pipeline xóa vật thể."""

    def __init__(
        self,
        inpainter: BackgroundInpainter | None = None,
        device: str | None = None,
        lpips_net: str = "alex",
    ) -> None:
        self.inpainter = inpainter or BackgroundInpainter(device=device)
        self.device = self.inpainter.device
        self.lpips_model = lpips.LPIPS(net=lpips_net).to(self.device)
        self.lpips_model.eval()

    @staticmethod
    def _compute_psnr(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
        if np.array_equal(gt_rgb, pred_rgb):
            return 100.0
        return float(peak_signal_noise_ratio(gt_rgb, pred_rgb, data_range=255))

    @staticmethod
    def _compute_ssim(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
        min_side = min(gt_rgb.shape[0], gt_rgb.shape[1])
        win_size = min(7, min_side if min_side % 2 == 1 else min_side - 1)
        win_size = max(3, win_size)
        return float(
            structural_similarity(
                gt_rgb,
                pred_rgb,
                channel_axis=2,
                data_range=255,
                win_size=win_size,
            )
        )

    def _compute_lpips(
        self,
        gt_rgb: np.ndarray,
        pred_rgb: np.ndarray,
        max_eval_size: int = 1024,
    ) -> float:
        """Tính khoảng cách cảm nhận LPIPS (càng thấp càng giống ảnh gốc)."""
        h, w = gt_rgb.shape[:2]
        if max(h, w) > max_eval_size:
            scale = max_eval_size / float(max(h, w))
            nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
            gt_eval = cv2.resize(gt_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            pred_eval = cv2.resize(pred_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            gt_eval, pred_eval = gt_rgb, pred_rgb

        t_gt = (
            torch.from_numpy(gt_eval)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(self.device)
            / 127.5
            - 1.0
        )
        t_pred = (
            torch.from_numpy(pred_eval)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(self.device)
            / 127.5
            - 1.0
        )

        with torch.inference_mode():
            dist = self.lpips_model(t_gt, t_pred)
        return float(dist.item())

    @staticmethod
    def _extract_eval_box(mask: np.ndarray, pad: int = 64) -> tuple[int, int, int, int]:
        ys, xs = np.where(mask > 0)
        h, w = mask.shape[:2]
        if len(xs) == 0:
            return (0, 0, w, h)
        x1 = max(0, int(xs.min()) - pad)
        y1 = max(0, int(ys.min()) - pad)
        x2 = min(w, int(xs.max()) + 1 + pad)
        y2 = min(h, int(ys.max()) + 1 + pad)
        return (x1, y1, x2, y2)

    def evaluate_single(
        self,
        image_rgb: np.ndarray,
        raw_mask: np.ndarray,
        image_name: str = "sample",
        use_roi_crop: bool = True,
        dilate_kernel: int = 11,
        blur_kernel: int = 11,
        max_size: int = 1280,
    ) -> SampleMetrics:
        """Đánh giá một cặp (ảnh gốc, mặt nạ) theo chế độ full_resize hoặc roi_crop."""
        h, w = image_rgb.shape[:2]
        refined = refine_mask(
            raw_mask=raw_mask,
            dilate_kernel=dilate_kernel,
            blur_kernel=blur_kernel,
        )

        result = self.inpainter.inpaint(
            image_rgb=image_rgb,
            inpaint_mask=refined.inpaint_mask,
            blend_alpha=refined.blend_alpha,
            max_size=max_size,
            use_roi_crop=use_roi_crop,
        )
        pred_rgb = result.final_rgb

        x1, y1, x2, y2 = self._extract_eval_box(refined.inpaint_mask, pad=64)
        gt_roi = image_rgb[y1:y2, x1:x2]
        pred_roi = pred_rgb[y1:y2, x1:x2]

        mask_area_pct = (float(np.count_nonzero(refined.inpaint_mask)) / float(h * w)) * 100.0
        mode_name = "roi_crop" if use_roi_crop else "full_resize"

        return SampleMetrics(
            image_name=image_name,
            width=w,
            height=h,
            mode=mode_name,
            mask_area_pct=round(mask_area_pct, 2),
            psnr_full=round(self._compute_psnr(image_rgb, pred_rgb), 3),
            ssim_full=round(self._compute_ssim(image_rgb, pred_rgb), 4),
            psnr_roi=round(self._compute_psnr(gt_roi, pred_roi), 3),
            ssim_roi=round(self._compute_ssim(gt_roi, pred_roi), 4),
            lpips_roi=round(self._compute_lpips(gt_roi, pred_roi), 4),
            elapsed_ms=round(result.elapsed_ms, 2),
        )

    def run_benchmark(
        self,
        image_dir: str | Path,
        output_csv: str | Path = "assets/benchmark_results.csv",
        compare_modes: tuple[bool, ...] = (False, True),
        max_images: int | None = None,
        seed: int = 42,
        dilate_kernel: int = 11,
        blur_kernel: int = 11,
        max_size: int = 1280,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Chạy benchmark tự động trên toàn bộ thư mục ảnh, xuất file CSV chi tiết
        và trả về (df_detail, df_summary).
        """
        img_folder = Path(image_dir)
        image_paths = sorted(
            p for p in img_folder.rglob("*") if p.suffix.lower() in VALID_IMAGE_EXTS
        )
        if max_images is not None:
            image_paths = image_paths[:max_images]

        if not image_paths:
            raise FileNotFoundError(f"Không tìm thấy ảnh hợp lệ trong thư mục: {img_folder}")

        records: list[dict] = []
        for idx, img_path in enumerate(tqdm(image_paths, desc="Benchmarking")):
            image_rgb = np.array(Image.open(img_path).convert("RGB"))
            h, w = image_rgb.shape[:2]

            # Dùng chung 1 mặt nạ ngẫu nhiên cố định cho cả 2 chế độ để so sánh công bằng
            mask = generate_irregular_mask(h, w, seed=seed + idx)

            for use_roi in compare_modes:
                metrics = self.evaluate_single(
                    image_rgb=image_rgb,
                    raw_mask=mask,
                    image_name=img_path.name,
                    use_roi_crop=use_roi,
                    dilate_kernel=dilate_kernel,
                    blur_kernel=blur_kernel,
                    max_size=max_size,
                )
                records.append(asdict(metrics))

        df_detail = pd.DataFrame(records)
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_detail.to_csv(output_path, index=False, encoding="utf-8-sig")

        metric_cols = [
            "mask_area_pct",
            "psnr_full",
            "ssim_full",
            "psnr_roi",
            "ssim_roi",
            "lpips_roi",
            "elapsed_ms",
        ]
        df_summary = df_detail.groupby("mode", as_index=False)[metric_cols].mean().round(4)
        return df_detail, df_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy benchmark định lượng PSNR, SSIM, LPIPS cho LaMa Full-Resize vs ROI-Cropping."
    )
    parser.add_argument("--image-dir", type=str, default="data/benchmark", help="Thư mục chứa ảnh test.")
    parser.add_argument("--output-csv", type=str, default="assets/benchmark_results.csv", help="Đường dẫn lưu CSV.")
    parser.add_argument("--max-images", type=int, default=None, help="Giới hạn số ảnh chạy thử.")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định cho mặt nạ ngẫu nhiên.")
    args = parser.parse_args()

    evaluator = InpaintingEvaluator()
    _, df_summary = evaluator.run_benchmark(
        image_dir=args.image_dir,
        output_csv=args.output_csv,
        max_images=args.max_images,
        seed=args.seed,
    )

    print("\n=== BẢNG TỔNG HỢP BENCHMARK (TRUNG BÌNH) ===")
    print(df_summary.to_string(index=False))
    print(f"\nĐã lưu chi tiết từng ảnh tại: {args.output_csv}")


if __name__ == "__main__":
    main()