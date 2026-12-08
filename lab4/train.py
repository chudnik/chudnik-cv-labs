"""Подготовка Open Images и обучение YOLOv4 для роз, мотоциклов и огурцов."""

import argparse
import csv
from pathlib import Path
import re
import subprocess
from time import perf_counter
from urllib.request import urlretrieve

import cv2

CLASSES = ["Rose", "Motorcycle", "Cucumber"]
DATA = Path("data/lab4")
OUTPUT = Path("results/lab4")
CONFIG = DATA / "yolov4-objects.cfg"
WEIGHTS = OUTPUT / "weights/yolov4-objects_best.weights"


def set_option(section, key, value):
    section, count = re.subn(r"(?m)^\s*" + key + r"\s*=.*$", f"{key}={value}", section)
    if count != 1:
        raise ValueError(f"В шаблоне cfg ожидался один параметр {key}")
    return section


def prepare(darknet):
    import fiftyone as fo
    import fiftyone.zoo as foz

    DATA.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "weights").mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "dataset.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "images", *CLASSES))
        for split, limit in (("train", 600), ("validation", 150), ("test", 150)):
            folder = DATA / split
            dataset = foz.load_zoo_dataset(
                "open-images-v7", split=split, label_types=["detections"],
                classes=CLASSES, only_matching=True, include_id=False,
                max_samples=limit, shuffle=True, seed=42,
                dataset_dir=str(DATA / "open-images"), label_field="ground_truth",
            )
            counts = dataset.count_values("ground_truth.detections.label")
            if any(counts.get(name, 0) == 0 for name in CLASSES):
                raise ValueError(f"В {split} отсутствует один из классов: {counts}; увеличьте limit")
            dataset.export(
                export_dir=str(folder), dataset_type=fo.types.YOLOv4Dataset,
                label_field="ground_truth", classes=CLASSES,
            )
            image_paths = (folder / "images.txt").read_text().splitlines()
            (DATA / f"{split}.txt").write_text(
                "".join(f"{folder / path}\n" for path in image_paths), encoding="utf-8",
            )
            writer.writerow((split, len(dataset), *(counts[name] for name in CLASSES)))
            print(f"{split}: {len(dataset)} изображений, рамки {counts}", flush=True)
    (DATA / "objects.names").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    for name, split in (("objects", "validation"), ("test", "test")):
        (DATA / f"{name}.data").write_text(
            f"classes=3\ntrain={DATA}/train.txt\nvalid={DATA}/{split}.txt\n"
            f"names={DATA}/objects.names\nbackup={OUTPUT}/weights\n", encoding="utf-8",
        )
    sections = ["[" + section for section in re.split(
        r"(?m)^\[", (darknet / "cfg/yolov4-custom.cfg").read_text(),
    )[1:]]
    for key, value in {"batch": 64, "subdivisions": 64, "width": 416, "height": 416,
                       "max_batches": 6000, "steps": "4800,5400"}.items():
        sections[0] = set_option(sections[0], key, value)
    yolo_layers = 0
    for index, section in enumerate(sections):
        if section.startswith("[yolo]"):
            sections[index] = set_option(set_option(section, "classes", 3), "random", 0)
            if not sections[index - 1].startswith("[convolutional]"):
                raise ValueError("Неожиданная структура шаблона YOLOv4")
            sections[index - 1] = set_option(sections[index - 1], "filters", 24)
            yolo_layers += 1
    if yolo_layers != 3:
        raise ValueError("Ожидались три выходных слоя YOLOv4")
    CONFIG.write_text("".join(sections), encoding="utf-8")
    initial = DATA / "yolov4.conv.137"
    if not initial.exists():
        temporary = initial.with_suffix(".part")
        urlretrieve(
            "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.conv.137",
            temporary,
        )
        temporary.replace(initial)


def run_darknet(darknet, command):
    started = perf_counter()
    with (OUTPUT / f"{command}.log").open("w", encoding="utf-8") as log:
        arguments = [str(darknet / "darknet"), "detector", command]
        if command == "train":
            arguments += [str(DATA / "objects.data"), str(CONFIG), str(DATA / "yolov4.conv.137"),
                          "-dont_show", "-map", "-gpus", "0"]
        else:
            arguments += [str(DATA / "test.data"), str(CONFIG), str(WEIGHTS),
                          "-thresh", "0.25", "-iou_thresh", "0.5", "-dont_show"]
        print(" ".join(arguments), flush=True)
        subprocess.run(arguments, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (OUTPUT / "time.csv").open("a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow((command, perf_counter() - started))
    print(f"Вывод Darknet: {OUTPUT / (command + '.log')}", flush=True)


def identify():
    model = cv2.dnn_DetectionModel(str(CONFIG), str(WEIGHTS))
    model.setInputParams(size=(416, 416), scale=1 / 255, swapRB=True)
    images = []
    for split in ("train", "validation", "test"):
        images.extend((DATA / f"{split}.txt").read_text().splitlines())
    folder = OUTPUT / "detections"
    folder.mkdir(exist_ok=True)
    with (OUTPUT / "detections.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "class", "confidence", "x", "y", "width", "height"))
        for image_path in images:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Не удалось прочитать {image_path}")
            ids, scores, boxes = model.detect(image, confThreshold=0.25, nmsThreshold=0.45)
            for class_id, confidence, box in zip(ids, scores, boxes):
                x, y, width, height = map(int, box)
                name = CLASSES[int(class_id)]
                writer.writerow((image_path, name, float(confidence), x, y, width, height))
                cv2.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), 2)
                cv2.putText(image, f"{name} {confidence:.2f}", (x, max(y, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            path = Path(image_path)
            name = f"{path.parent.parent.name}_{path.stem}.jpg"
            if not cv2.imwrite(str(folder / name), image):
                raise OSError(f"Не удалось сохранить {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--darknet", type=Path, default=Path("data/darknet"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        prepare(args.darknet)
    elif args.command == "train":
        run_darknet(args.darknet, "train")
    else:
        run_darknet(args.darknet, "map")
        identify()
