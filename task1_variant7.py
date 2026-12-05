#!/usr/bin/env python3
import argparse
import csv
import math
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent


def read_image(path):
    if not path.is_file():
        raise FileNotFoundError(f"Немає зображення: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не вдалося прочитати зображення: {path}")
    return image


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Не вдалося закодувати PNG: {path}")
    encoded.tofile(path)


def load_font(custom=None):
    candidates = [custom] if custom else []
    candidates += [str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf"),
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, 19)
        except OSError:
            pass
    raise FileNotFoundError("Не знайдено шрифт для кирилиці.")


def caption(image, lines, font):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    width = max(image.shape[1], *(int(probe.textlength(line, font=font)) + 24 for line in lines))
    canvas = Image.new("RGB", (width, image.shape[0] + 30 * len(lines) + 12), "white")
    canvas.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((12, image.shape[0] + 5 + i * 30), line, fill="black", font=font)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def centered_roi(width, height, fraction):
    crop_w, crop_h = max(1, round(width * fraction)), max(1, round(height * fraction))
    return (width - crop_w) // 2, (height - crop_h) // 2, crop_w, crop_h


def crop_image(image, roi):
    x, y, width, height = roi
    h, w = image.shape[:2]
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > w or y + height > h:
        raise ValueError(f"ROI {roi} виходить за межі зображення {w}x{h} або має нульовий розмір.")
    return image[y:y + height, x:x + width].copy()


def extract_contours(image, low, high, kernel, mode, min_area):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (kernel, kernel), 0) if kernel > 1 else gray.copy()
    edges = cv2.Canny(smooth, low, high)
    contours, _ = cv2.findContours(edges.copy(), mode, cv2.CHAIN_APPROX_SIMPLE)
    selected = [c for c in contours if cv2.contourArea(c) >= min_area]
    overlay = image.copy()
    cv2.drawContours(overlay, selected, -1, (0, 255, 0), 2)
    return edges, overlay, len(contours), len(selected)


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--input", type=Path, default=BASE / "images/input.jpg")
    result.add_argument("--output", type=Path, default=BASE / "results/task1")
    result.add_argument("--surname", default="Даниш")
    result.add_argument("--font")
    result.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    result.add_argument("--mode", choices=["tree", "external", "list"], default="tree")
    result.add_argument("--min-area", type=float, default=0)
    return result


def main():
    arguments = parser()
    args = arguments.parse_args()
    if not math.isfinite(args.min_area) or args.min_area < 0:
        arguments.error("--min-area має бути скінченним невід'ємним числом")
    global cv2, np, Image, ImageDraw, ImageFont
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        print(f"Відсутня залежність: {exc}\n", file=sys.stderr)
        return 1
    try:
        image = read_image(args.input)
        font = load_font(args.font)
        height, width = image.shape[:2]
        roi = tuple(args.roi) if args.roi else centered_roi(width, height, 0.8)
        crop = crop_image(image, roi)
        out = args.output
        save_image(out / "00_original.png", caption(image, [f"Оригінал {width}x{height}. {args.surname}"], font))

        crop_rows = []
        for i, fraction in enumerate((0.9, 0.7, 0.5), 1):
            test_roi = centered_roi(width, height, fraction)
            cropped = crop_image(image, test_roi)
            save_image(out / f"01_crop_{i}.png", caption(cropped,
                [f"Кадрування: {fraction:.0%} ширини й висоти; ROI={test_roi}", args.surname], font))
            crop_rows.append(dict(fraction=fraction, x=test_roi[0], y=test_roi[1],
                                  width=test_roi[2], height=test_roi[3]))
        write_csv(out / "crop_parameters.csv", crop_rows)
        save_image(out / "02_selected_crop_raw.png", crop)
        save_image(out / "02_selected_crop.png", caption(crop, [f"Кадрування: ROI={roi}", args.surname], font))

        modes = {"tree": cv2.RETR_TREE, "external": cv2.RETR_EXTERNAL, "list": cv2.RETR_LIST}
        experiments = [(30, 90, 5), (60, 150, 5), (100, 220, 5), (60, 150, 1), (60, 150, 9)]
        rows = []
        for i, (low, high, kernel) in enumerate(experiments, 1):
            edges, overlay, total, kept = extract_contours(crop, low, high, kernel, modes[args.mode], args.min_area)
            description = f"Canny={low}/{high}; Gaussian={kernel}x{kernel}; контурів={kept}"
            save_image(out / f"03_edges_{i}_raw.png", edges)
            save_image(out / f"03_edges_{i}.png", caption(edges, ["Межі: " + description, args.surname], font))
            save_image(out / f"04_contours_{i}.png", caption(overlay,
                ["Кадрування + виділення контурів", description, f"{args.surname}; режим={args.mode}"], font))
            rows.append(dict(experiment=i, canny_low=low, canny_high=high, gaussian_kernel=kernel,
                             retrieval_mode=args.mode, min_area=args.min_area,
                             contours_found=total, contours_drawn=kept,
                             edge_pixels=int(np.count_nonzero(edges)),
                             edge_fraction=float(np.count_nonzero(edges) / edges.size),
                             roi_x=roi[0], roi_y=roi[1], roi_width=roi[2], roi_height=roi[3]))
            print(f"Дослід {i}: {description}")
        write_csv(out / "contour_parameters.csv", rows)
        print(f"Результати збережено: {out.resolve()}")
        return 0
    except (OSError, ValueError, cv2.error) as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
