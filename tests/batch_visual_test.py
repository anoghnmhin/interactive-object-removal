import sys
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentor import InteractiveSegmentor
from src.mask_processor import refine_mask
from src.inpainter import BackgroundInpainter

WINDOW_NAME = "Week 1 Visual Test - SAM 2 + OpenCV + LaMa"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def compute_display_size(width: int, height: int, max_w: int = 1280, max_h: int = 800) -> tuple[int, int]:
    scale = min(max_w / width, max_h / height, 1.0)
    return int(width * scale), int(height * scale)


def main() -> None:
    input_dir = PROJECT_ROOT / "data" / "raw_images"
    output_dir = PROJECT_ROOT / "assets" / "week1_samples"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Bỏ qua các file mask đã lưu trước đó
    image_paths = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in VALID_EXTS and not p.stem.endswith(("_mask", "_refined"))
    )
    if not image_paths:
        raise FileNotFoundError(f"Hãy chép 15-20 ảnh thực tế vào thư mục: {input_dir}")

    print(f"Tìm thấy {len(image_paths)} ảnh kiểm thử. Đang tải mô hình SAM 2 và LaMa...")
    segmentor = InteractiveSegmentor(
        checkpoint_path=str(PROJECT_ROOT / "weights" / "sam2.1_hiera_tiny.pt")
    )
    inpainter = BackgroundInpainter()
    print("Sẵn sàng!")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    idx = 0
    while 0 <= idx < len(image_paths):
        img_path = image_paths[idx]
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            idx += 1
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_bgr.shape[:2]

        print(f"\n[{idx + 1}/{len(image_paths)}] Đang xử lý: {img_path.name} ({w}x{h})")
        segmentor.set_image(image_rgb)

        click_coords: list[tuple[int, int]] = []
        click_labels: list[int] = []
        current_mask = np.zeros((h, w), dtype=np.uint8)
        result_bgr: np.ndarray | None = None
        dilate_k = 11

        def render_view() -> np.ndarray:
            if result_bgr is not None:
                # Hiển thị song song Trước | Sau
                divider = np.full((h, 6, 3), 255, dtype=np.uint8)
                canvas = np.hstack([image_bgr, divider, result_bgr])
                bar = f"[{idx + 1}/{len(image_paths)}] {img_path.name} | [S: Save] [R: Redo] [N: Next] [P: Prev] [ESC: Quit]"
            else:
                canvas = image_bgr.copy()
                if np.any(current_mask == 255):
                    canvas[current_mask == 255] = (
                        canvas[current_mask == 255] * 0.55 + np.array([255, 140, 0]) * 0.45
                    ).astype(np.uint8)
                radius = max(4, min(h, w) // 120)
                for (x, y), label in zip(click_coords, click_labels):
                    color = (0, 255, 0) if label == 1 else (0, 0, 255)
                    cv2.circle(canvas, (x, y), radius, color, -1)
                    cv2.circle(canvas, (x, y), radius + 1, (255, 255, 255), 2)
                bar = (
                    f"[{idx + 1}/{len(image_paths)}] {img_path.name} | Dilate={dilate_k} | "
                    "[L/R-Click] [SPACE: Erase] [+/-: Dilate] [R: Reset] [N: Next]"
                )

            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 36), (20, 20, 20), -1)
            cv2.putText(canvas, bar, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            return canvas

        def refresh_window() -> None:
            view = render_view()
            disp_w, disp_h = compute_display_size(view.shape[1], view.shape[0])
            cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)
            cv2.imshow(WINDOW_NAME, view)

        def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
            nonlocal current_mask
            if result_bgr is not None:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                click_coords.append((x, y))
                click_labels.append(1)
            elif event == cv2.EVENT_RBUTTONDOWN:
                click_coords.append((x, y))
                click_labels.append(0)
            else:
                return
            current_mask, score = segmentor.predict_mask(click_coords, click_labels)
            print(f"  + {len(click_coords)} điểm | IoU: {score:.3f}")
            refresh_window()

        cv2.setMouseCallback(WINDOW_NAME, on_mouse)
        refresh_window()

        quit_all = False
        while True:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                quit_all = True
                break

            key = cv2.waitKey(20) & 0xFF
            if key == 32 and np.any(current_mask == 255):  # Phím SPACE: Chạy OpenCV + LaMa
                refined = refine_mask(current_mask, dilate_kernel=dilate_k, blur_kernel=dilate_k)
                inpaint_res = inpainter.inpaint(
                    image_rgb=image_rgb,
                    inpaint_mask=refined.inpaint_mask,
                    blend_alpha=refined.blend_alpha,
                )
                result_bgr = cv2.cvtColor(inpaint_res.final_rgb, cv2.COLOR_RGB2BGR)
                print(f"  -> Đã xóa vật thể trong {inpaint_res.elapsed_ms:.1f} ms (dilate={dilate_k})")
                refresh_window()
            elif key in (ord("+"), ord("=")):
                dilate_k = min(31, dilate_k + 4)
                print(f"  -> Tăng dilate_kernel = {dilate_k}")
                refresh_window()
            elif key == ord("-"):
                dilate_k = max(3, dilate_k - 4)
                print(f"  -> Giảm dilate_kernel = {dilate_k}")
                refresh_window()
            elif key == ord("r"):
                click_coords.clear()
                click_labels.clear()
                current_mask = np.zeros((h, w), dtype=np.uint8)
                result_bgr = None
                refresh_window()
            elif key == ord("s") and result_bgr is not None:
                divider = np.full((h, 6, 3), 255, dtype=np.uint8)
                comp = np.hstack([image_bgr, divider, result_bgr])
                out_comp = output_dir / f"{img_path.stem}_before_after.jpg"
                out_clean = output_dir / f"{img_path.stem}_clean.jpg"
                cv2.imwrite(str(out_comp), comp)
                cv2.imwrite(str(out_clean), result_bgr)
                print(f"  -> Đã lưu cặp ảnh so sánh tại: {out_comp}")
            elif key == ord("n"):
                idx += 1
                break
            elif key == ord("p"):
                idx = max(0, idx - 1)
                break
            elif key in (27, ord("q")):
                quit_all = True
                break

        if quit_all:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()