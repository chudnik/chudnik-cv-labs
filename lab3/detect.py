"""YOLOv4: десять изображений COCO, precision/recall и фильтрация классов."""

import argparse
import csv
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = Path("data/lab3")
MODEL = Path("data/yolov4")
OUTPUT = Path("results/lab3")
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        last_error = None
        for attempt in range(3):
            try:
                print(f"Скачивание {url} (попытка {attempt + 1}/3)", flush=True)
                request = Request(url, headers={"User-Agent": "timro-lab/1.0"})
                with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                    expected = response.headers.get("Content-Length")
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                        total += len(chunk)
                if not total or (expected and total != int(expected)):
                    raise IOError(f"Неполная загрузка: получено {total} байт, ожидалось {expected}")
                temporary.replace(path)
                return
            except (OSError, TimeoutError) as error:
                last_error = error
                temporary.unlink(missing_ok=True)
                if attempt < 2:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Не удалось скачать {url}: {last_error}") from last_error


def select_images(coco):
    selected = []
    for image_id in sorted(coco.imgs):
        annotations = coco.loadAnns(coco.getAnnIds(imgIds=[image_id], iscrowd=False))
        if len({item["category_id"] for item in annotations}) >= 3:
            selected.append(image_id)
        if len(selected) == 10:
            return selected
    raise ValueError("В разметке нет десяти изображений с тремя разными классами")


def prepare():
    base = "https://raw.githubusercontent.com/AlexeyAB/darknet/master/"
    download(base + "cfg/yolov4.cfg", MODEL / "yolov4.cfg")
    download(base + "data/coco.names", MODEL / "coco.names")
    download(
        "https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4.weights",
        MODEL / "yolov4.weights",
    )
    annotations = DATA / "annotations/instances_val2017.json"
    if not annotations.exists():
        archive = DATA / "annotations_trainval2017.zip"
        # Региональный HTTPS endpoint S3 обходит устаревший HTTP адрес COCO
        # и сертификат wildcard, который не соответствует images.cocodataset.org.
        download(
            "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/"
            "annotations/annotations_trainval2017.zip",
            archive,
        )
        with ZipFile(archive) as file:
            bad_file = file.testzip()
            if bad_file:
                raise IOError(f"Повреждён файл в архиве COCO: {bad_file}")
            file.extract("annotations/instances_val2017.json", DATA)
    coco = COCO(str(annotations))
    for image_id in select_images(coco):
        image = coco.imgs[image_id]
        filename = image["file_name"]
        image_url = (
            "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/"
            f"val2017/{filename}"
        )
        download(image_url, DATA / "images" / filename)


def evaluate(coco, predictions, image_ids):
    detected = COCO()
    detected.dataset = {
        "images": coco.loadImgs(image_ids), "categories": coco.loadCats(coco.getCatIds()),
        "annotations": [dict(item, id=index + 1, area=item["bbox"][2] * item["bbox"][3], iscrowd=0)
                        for index, item in enumerate(predictions)],
    }
    detected.createIndex()
    evaluator = COCOeval(coco, detected, "bbox")
    evaluator.params.imgIds = image_ids
    evaluator.params.iouThrs = np.array([0.5])
    evaluator.params.areaRng = [[0, 1e10]]
    evaluator.params.maxDets = [100]
    evaluator.evaluate()
    counts = {image_id: np.zeros(3, dtype=int) for image_id in image_ids}
    # COCOeval уже сопоставил рамки по классу и IoU; здесь только подсчёт TP, FP, FN.
    for item in evaluator.evalImgs:
        if item is None:
            continue
        matches = item["dtMatches"][0] > 0
        usable = ~item["dtIgnore"][0]
        tp = np.count_nonzero(matches & usable)
        fp = np.count_nonzero(~matches & usable)
        # В разных версиях pycocotools gtIgnore может быть float или bool.
        gt_ignore = np.asarray(item["gtIgnore"], dtype=bool)
        fn = np.count_nonzero((item["gtMatches"][0] == 0) & ~gt_ignore)
        counts[item["image_id"]] += (tp, fp, fn)
    return counts


def run():
    coco = COCO(str(DATA / "annotations/instances_val2017.json"))
    image_ids = select_images(coco)
    category_ids = sorted(coco.getCatIds())
    names = (MODEL / "coco.names").read_text().splitlines()
    model = cv2.dnn_DetectionModel(str(MODEL / "yolov4.cfg"), str(MODEL / "yolov4.weights"))
    model.setInputParams(size=(416, 416), scale=1 / 255, swapRB=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for threshold in THRESHOLDS:
        predictions = []
        for image_id in image_ids:
            image = cv2.imread(str(DATA / "images" / coco.imgs[image_id]["file_name"]))
            if image is None:
                raise ValueError(f"Не удалось прочитать изображение {image_id}; выполните download")
            targets = image.copy()
            ids, scores, boxes = model.detect(image, confThreshold=threshold, nmsThreshold=0.4)
            for class_id, score, box in zip(ids, scores, boxes):
                class_id = int(class_id)
                x, y, width, height = map(int, box)
                predictions.append({"image_id": image_id, "category_id": category_ids[class_id],
                                    "bbox": [x, y, width, height], "score": float(score)})
                caption = f"{names[class_id]} {score:.2f}"
                cv2.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), 2)
                cv2.putText(image, caption, (x, max(15, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                if names[class_id] in ("toothbrush", "hair drier"):
                    cv2.rectangle(targets, (x, y), (x + width, y + height), (0, 255, 0), 2)
                    cv2.putText(targets, caption, (x, max(15, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            for suffix, result in (("all", image), ("toothbrush_hair_drier", targets)):
                if not cv2.imwrite(str(OUTPUT / f"{image_id}_{threshold:.1f}_{suffix}.jpg"), result):
                    raise OSError("Не удалось записать изображение")
        (OUTPUT / f"detections_{threshold:.1f}.json").write_text(json.dumps(predictions), encoding="utf-8")
        counts = evaluate(coco, predictions, image_ids)
        counts["all"] = np.sum(list(counts.values()), axis=0)
        for image_id, (tp, fp, fn) in counts.items():
            rows.append({"threshold": threshold, "image_id": image_id, "tp": int(tp),
                         "fp": int(fp), "fn": int(fn),
                         "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                         "recall": float(tp / (tp + fn)) if tp + fn else 0.0})
    with (OUTPUT / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("threshold  precision  recall")
    for row in rows:
        if row["image_id"] == "all":
            print(f"{row['threshold']:.1f}        {row['precision']:.4f}     {row['recall']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "run"))
    args = parser.parse_args()
    prepare() if args.command == "download" else run()
