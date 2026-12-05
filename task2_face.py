#!/usr/bin/env python3
import argparse
import bz2
import csv
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error

BASE = Path(__file__).resolve().parent
MODEL_URL = "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def download_model(path):
    if path.is_file():
        print(f"Модель уже є: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print("Завантаження і розпакування моделі dlib")
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Lab3/1.0"})
        # Потокове розпакування: не тримаємо весь архів у пам'яті.
        with urllib.request.urlopen(request, timeout=30) as response:
            decompressor = bz2.BZ2Decompressor()
            with temporary.open("wb") as target:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(decompressor.decompress(chunk))
            if not decompressor.eof:
                raise ValueError("Архів моделі завантажено не повністю")
        if temporary.stat().st_size == 0:
            raise ValueError("Завантажена модель порожня")
        temporary.replace(path)
        print(f"Модель готова: {path.resolve()}")
    finally:
        if temporary.exists():
            temporary.unlink()


def read_image(path):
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
    raise FileNotFoundError("Не знайдено шрифт із кирилицею.")


def caption(image, lines, font):
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    width = max(image.shape[1], *(int(probe.textlength(line, font=font)) + 24 for line in lines))
    canvas = Image.new("RGB", (width, image.shape[0] + len(lines) * 30 + 12), "white")
    canvas.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((12, image.shape[0] + 5 + i * 30), line, fill="black", font=font)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--input", type=Path, default=BASE / "images/faces")
    result.add_argument("--output", type=Path, default=BASE / "results/task2")
    result.add_argument("--model", type=Path, default=BASE / "models/shape_predictor_68_face_landmarks.dat")
    result.add_argument("--download-model", action="store_true")
    result.add_argument("--upsample", type=int, choices=range(0, 4), default=1)
    result.add_argument("--numbers", action="store_true")
    result.add_argument("--surname", default="Даниш")
    result.add_argument("--font")
    return result


def main():
    args = parser().parse_args()
    if args.download_model:
        try:
            download_model(args.model)
            return 0
        except (OSError, ValueError, EOFError, urllib.error.URLError) as exc:
            print(f"Не вдалося завантажити модель: {exc}", file=sys.stderr)
            return 1
    global cv2, np, Image, ImageDraw, ImageFont
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        import dlib
    except ImportError as exc:
        print(f"Відсутня залежність: {exc}",
              file=sys.stderr)
        return 1
    try:
        if not args.model.is_file():
            raise FileNotFoundError(f"Немає моделі: {args.model}\n")
        if args.input.is_file() and args.input.suffix.lower() in EXTENSIONS:
            files = [args.input]
        elif args.input.is_dir():
            files = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        else:
            raise FileNotFoundError(f"Немає папки або підтримуваного зображення: {args.input}")
        if not files:
            raise ValueError("Папка порожня.")
        if len(files) < 2:
            print("Менше двух зображень.")
        font = load_font(args.font)
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(str(args.model))
        args.output.mkdir(parents=True, exist_ok=True)
        summary = []
        had_processing_error = False
        for index, path in enumerate(files, 1):
            prefix = f"{index:02d}_{path.stem}"
            row = dict(file=path.name, width="", height="", faces_found=0,
                       status="", inference_ms="", upsample=args.upsample,
                       visual_assessment="", error="")
            try:
                image = read_image(path)
                row.update(width=image.shape[1], height=image.shape[0])
                # OpenCV дає BGR, dlib отримує RGB-масив uint8.
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                started = time.perf_counter()
                faces = detector(rgb, args.upsample)
                shapes = [predictor(rgb, face) for face in faces]
                if any(shape.num_parts != 68 for shape in shapes):
                    raise ValueError("Модель повернула іншу кількість точок; потрібна модель на 68 точок.")
                row["inference_ms"] = round((time.perf_counter() - started) * 1000, 2)
                row["faces_found"] = len(faces)
                row["status"] = "no_face" if not faces else "one_face" if len(faces) == 1 else "multiple_faces"
                overlay = image.copy()
                coordinates = []
                for face_index, (face, shape) in enumerate(zip(faces, shapes)):
                    cv2.rectangle(overlay, (face.left(), face.top()), (face.right(), face.bottom()), (255, 180, 0), 2)
                    points = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
                    groups = [(0, 17, False), (17, 22, False), (22, 27, False),
                              (27, 31, False), (31, 36, False), (36, 42, True),
                              (42, 48, True), (48, 60, True), (60, 68, True)]
                    colors = [(0, 220, 0), (255, 160, 0), (255, 160, 0), (0, 220, 255),
                              (0, 220, 255), (255, 0, 200), (255, 0, 200), (0, 0, 255), (0, 130, 255)]
                    for (start, end, closed), color in zip(groups, colors):
                        polygon = np.array(points[start:end], dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(overlay, [polygon], closed, color, 1, cv2.LINE_AA)
                    for number, (x, y) in enumerate(points):
                        cv2.circle(overlay, (x, y), 2, (0, 255, 0), -1)
                        if args.numbers:
                            cv2.putText(overlay, str(number), (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.3, (255, 255, 255), 1, cv2.LINE_AA)
                    coordinates.append(dict(face_index=face_index,
                        rectangle=dict(left=face.left(), top=face.top(), right=face.right(), bottom=face.bottom()),
                        landmarks=[dict(index=i, x=x, y=y) for i, (x, y) in enumerate(points)]))
                message = "Обличчя не знайдено" if not faces else f"Знайдено облич: {len(faces)}; по 68 точок"
                if len(faces) > 1:
                    print(f"Увага: {path.name}: кілька облич; перевірте, яке належить потрібній людині.")
                save_image(args.output / f"{prefix}_landmarks.png", caption(overlay,
                    [f"Ключові точки обличчя: {path.name}", f"{message}. {args.surname}"], font))
                with (args.output / f"{prefix}_landmarks.json").open("w", encoding="utf-8") as stream:
                    json.dump(dict(source=path.name, image_width=image.shape[1], image_height=image.shape[0],
                                   model=args.model.name, upsample=args.upsample, faces=coordinates),
                              stream, ensure_ascii=False, indent=2)
                print(f"{path.name}: {message}; {row['inference_ms']} мс")
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                row.update(status="error", error=str(exc))
                had_processing_error = True
                print(f"Помилка {path.name}: {exc}", file=sys.stderr)
            summary.append(row)
        with (args.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print(f"Результати: {args.output.resolve()}")
        return 1 if had_processing_error else 0
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
