import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

# Đảm bảo import được thư mục src/ khi chạy trực tiếp từ terminal
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentor import InteractiveSegmentor

WINDOW_NAME = "SAM 2 Interactive Click Demo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Công cụ click chuột chọn vật thể và lưu Binary Mask bằng SAM 2."
    )
    parser.add_argument(
        "--image",
        type=str,
        default="data/raw_images/sample.jpg",
        help="Đường dẫn ảnh đầu vào.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw_images/sample_mask.png",
        help="Đường dẫn lưu file Binary Mask đầu ra.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="weights/sam2.1_hiera_tiny.pt",
        help="Đường dẫn file trọng số SAM 2.",
    )
    return parser.parse_args()


def compute_display_size(width: int, height: int, max_w: int = 1200, max_h: int = 800) -> tuple[int, int]:
    """Tính kích thước cửa sổ hiển thị phù hợp màn hình, giữ nguyên tỷ lệ ảnh gốc."""
    scale = min(max_w / width, max_h / height, 1.0)
    return int(width * scale), int(height * scale)


def main() -> None:
    args = parse_args()
    image_path = PROJECT_ROOT / args.image if not Path(args.image).is_absolute() else Path(args.image)
    output_path = PROJECT_ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    checkpoint_path = (
        PROJECT_ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    )

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh tại: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_bgr.shape[:2]

    print(f"Đang tải mô hình SAM 2 và mã hóa ảnh ({w}x{h})...")
    segmentor = InteractiveSegmentor(checkpoint_path=str(checkpoint_path))
    segmentor.set_image(image_rgb)
    print("Sẵn sàng! Hãy click lên cửa sổ ảnh để chọn vật thể.")

    click_coords: list[tuple[int, int]] = []
    click_labels: list[int] = []
    current_mask = np.zeros((h, w), dtype=np.uint8)
    current_score = 0.0

    def render_preview() -> np.ndarray:
        overlay = image_bgr.copy()

        # Phủ màu cam xanh bán trong suốt lên vùng vật thể đang được chọn
        if np.any(current_mask == 255):
            overlay[current_mask == 255] = (
                overlay[current_mask == 255] * 0.55 + np.array([255, 140, 0]) * 0.45
            ).astype(np.uint8)

        # Vẽ điểm click (xanh lá = chọn vật thể, đỏ = loại trừ nền)
        radius = max(4, min(h, w) // 120)
        for (x, y), label in zip(click_coords, click_labels):
            color = (0, 255, 0) if label == 1 else (0, 0, 255)
            cv2.circle(overlay, (x, y), radius=radius, color=color, thickness=-1)
            cv2.circle(overlay, (x, y), radius=radius + 1, color=(255, 255, 255), thickness=2)

        # Thanh thông tin trạng thái (dùng tiếng Anh không dấu để tránh lỗi font OpenCV)
        status_text = (
            f"Points: {len(click_coords)} | Score: {current_score:.3f} | "
            "[L-Click: Add] [R-Click: Exclude] [Z: Undo] [R: Reset] [S: Save] [ESC: Quit]"
        )
        cv2.rectangle(overlay, (0, 0), (w, 34), (20, 20, 20), thickness=-1)
        cv2.putText(
            overlay,
            status_text,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return overlay

    def update_mask() -> None:
        nonlocal current_mask, current_score
        if not click_coords:
            current_mask = np.zeros((h, w), dtype=np.uint8)
            current_score = 0.0
        else:
            current_mask, current_score = segmentor.predict_mask(click_coords, click_labels)
            print(f"Số điểm: {len(click_coords)} | Độ tin cậy (IoU): {current_score:.4f}")
        cv2.imshow(WINDOW_NAME, render_preview())

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            click_coords.append((x, y))
            click_labels.append(1)
            update_mask()
        elif event == cv2.EVENT_RBUTTONDOWN:
            click_coords.append((x, y))
            click_labels.append(0)
            update_mask()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    disp_w, disp_h = compute_display_size(w, h)
    cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    cv2.imshow(WINDOW_NAME, render_preview())

    while True:
        # Tự động thoát nếu người dùng bấm nút X đóng cửa sổ
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        key = cv2.waitKey(20) & 0xFF
        if key == ord("z") and click_coords:
            click_coords.pop()
            click_labels.pop()
            update_mask()
        elif key == ord("r"):
            click_coords.clear()
            click_labels.clear()
            update_mask()
            print("Đã đặt lại toàn bộ điểm chọn.")
        elif key == ord("s"):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), current_mask)
            print(f"Đã lưu Binary Mask tại: {output_path}")
            print(f"Danh sách tọa độ để copy sang Notebook:")
            print(f"  point_coords = {click_coords}")
            print(f"  point_labels = {click_labels}")
            break
        elif key in (27, ord("q")):  # ESC hoặc Q
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()