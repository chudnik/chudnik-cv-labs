"""YOLOv4 на первом кадре и dlib.correlation_tracker для велосипедиста."""

import argparse
import csv
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import cv2
import dlib
import numpy as np

DATA = Path("data/lab5")
MODEL = Path("data/yolov4")
OUTPUT = Path("results/lab5")


def download_model():
    """Получить только необходимые файлы COCO YOLOv4 без датасета COCO."""
    base = "https://raw.githubusercontent.com/AlexeyAB/darknet/master/"
    files = {
        "cfg/yolov4.cfg": MODEL / "yolov4.cfg",
        "data/coco.names": MODEL / "coco.names",
        "https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4.weights":
            MODEL / "yolov4.weights",
    }
    MODEL.mkdir(parents=True, exist_ok=True)
    for source, target in files.items():
        if target.exists():
            continue
        url = source if source.startswith("https://") else base + source
        temporary = target.with_suffix(target.suffix + ".part")
        try:
            urlretrieve(url, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def download_video():
    download_model()
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / "DAVIS-2017-trainval-480p.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        urlretrieve(
            "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip",
            temporary,
        )
        temporary.replace(archive)
    writer = None
    try:
        with ZipFile(archive) as file:
            frames = sorted(name for name in file.namelist()
                            if "/JPEGImages/480p/bike-packing/" in name and name.lower().endswith(".jpg"))
            if not frames:
                raise ValueError("В архиве DAVIS нет кадров bike-packing")
            for name in frames:
                frame = cv2.imdecode(np.frombuffer(file.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Не удалось прочитать {name}")
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(DATA / "bike-packing.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             25.0, (width, height))
                    if not writer.isOpened():
                        raise OSError("Не удалось создать видео")
                writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
    print(f"Видео: {DATA / 'bike-packing.mp4'} (кадры DAVIS, 25 FPS)")


def cyclist_boxes(class_ids, confidences, boxes, names, frame):
    people = [index for index, value in enumerate(class_ids) if names[int(value)] == "person"]
    bicycles = [index for index, value in enumerate(class_ids) if names[int(value)] == "bicycle"]
    rectangles = [dlib.rectangle(int(x), int(y), int(x + width - 1), int(y + height - 1))
                  for x, y, width, height in boxes]
    candidates = []
    for bicycle in bicycles:
        overlaps = [(rectangles[bicycle].intersect(rectangles[person]).area()
                     / max(1, min(rectangles[bicycle].area(), rectangles[person].area())), person)
                    for person in people]
        if not overlaps:
            continue
        overlap, person = max(overlaps)
        if overlap < 0.1:
            continue
        # В COCO нет класса cyclist: объединяем пересекающиеся person и bicycle.
        first, second = rectangles[person], rectangles[bicycle]
        rectangle = dlib.rectangle(
            min(first.left(), second.left()), min(first.top(), second.top()),
            max(first.right(), second.right()), max(first.bottom(), second.bottom()),
        ).intersect(dlib.rectangle(0, 0, frame.shape[1] - 1, frame.shape[0] - 1))
        if not rectangle.is_empty():
            candidates.append((bicycle, float(min(confidences[bicycle], confidences[person])), rectangle))
    return candidates


def track(video):
    capture = cv2.VideoCapture(str(video))
    writer = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Не удалось прочитать первый кадр {video}")
        names = (MODEL / "coco.names").read_text().splitlines()
        model = cv2.dnn_DetectionModel(str(MODEL / "yolov4.cfg"), str(MODEL / "yolov4.weights"))
        model.setInputParams(size=(416, 416), scale=1 / 255, swapRB=True)
        class_ids, confidences, boxes = model.detect(frame, confThreshold=0.3, nmsThreshold=0.4)
        class_ids = np.asarray(class_ids).reshape(-1)
        confidences = np.asarray(confidences).reshape(-1)
        boxes = np.asarray(boxes).reshape(-1, 4)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with (OUTPUT / "first_frame.csv").open("w", newline="", encoding="utf-8") as file:
            table = csv.writer(file)
            table.writerow(("id", "class_id", "class", "confidence", "x", "y", "width", "height"))
            for index, (class_id, confidence, box) in enumerate(zip(class_ids, confidences, boxes)):
                table.writerow((index, int(class_id), names[int(class_id)], float(confidence), *map(int, box)))
        candidates = cyclist_boxes(class_ids, confidences, boxes, names, frame)
        if not candidates:
            raise ValueError("На первом кадре нет пересекающихся person и bicycle с уверенностью ≥ 0.3")
        identifier, confidence, rectangle = min(candidates, key=lambda item: item[1])
        tracker = dlib.correlation_tracker()
        tracker.start_track(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), rectangle)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("В видео отсутствует корректная частота кадров")
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(OUTPUT / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        if not writer.isOpened():
            raise OSError("Не удалось открыть выходное видео")
        with (OUTPUT / "trajectory.csv").open("w", newline="", encoding="utf-8") as file:
            table = csv.writer(file)
            table.writerow(("frame", "id", "initial_confidence", "tracker_quality", "x", "y", "width", "height"))
            frame_id = 0
            while ok:
                quality = ""
                if frame_id:
                    quality = tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                position = tracker.get_position()
                x, y = round(position.left()), round(position.top())
                right, bottom = round(position.right()), round(position.bottom())
                table.writerow((frame_id, identifier, confidence, quality, x, y, right - x + 1, bottom - y + 1))
                cv2.rectangle(frame, (x, y), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, f"cyclist {identifier}, initial confidence {confidence:.2f}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                writer.write(frame)
                ok, frame = capture.read()
                frame_id += 1
        print(f"Выбран велосипедист {identifier}, confidence={confidence:.4f}; результаты: {OUTPUT}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "run"))
    parser.add_argument("--video", type=Path, default=DATA / "bike-packing.mp4")
    args = parser.parse_args()
    download_video() if args.command == "download" else track(args.video)
