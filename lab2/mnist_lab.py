"""MNIST: поиск компактной MLP и сравнение с tanh на 20 000 примерах."""

import csv
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
MAX_WIDTH = 256
MAX_EPOCHS = 200
PATIENCE = 15
TARGET_ACCURACY = 0.97
CLASSES = np.arange(10)
OUTPUT = Path("results/lab2")


def metrics(model, images, labels):
    probabilities = model.predict_proba(images)
    return {
        "loss": log_loss(labels, probabilities, labels=CLASSES),
        "accuracy": accuracy_score(labels, model.classes_[probabilities.argmax(axis=1)]),
    }


def train(name, width, activation, images, labels, validation, history_writer):
    model = MLPClassifier(
        hidden_layer_sizes=(width,), activation=activation, solver="adam",
        batch_size=256, learning_rate_init=0.001, random_state=SEED,
    )
    best_loss = float("inf")
    stale = 0
    history = []
    started = perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        # partial_fit выполняет одну эпоху, сохраняя состояние Adam между вызовами.
        model.partial_fit(images, labels, classes=CLASSES)
        training_metrics = metrics(model, images, labels)
        validation_metrics = metrics(model, *validation)
        row = {"name": name, "epoch": epoch}
        row.update({f"train_{key}": value for key, value in training_metrics.items()})
        row.update({f"val_{key}": value for key, value in validation_metrics.items()})
        history_writer.writerow(row)
        history.append(row)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_model = deepcopy(model)
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    result = {
        "name": name, "width": width, "activation": activation,
        "train_size": len(labels), "epochs": epoch, "best_epoch": best_epoch,
        "seconds": perf_counter() - started,
        "parameters": sum(weights.size for weights in best_model.coefs_)
        + sum(bias.size for bias in best_model.intercepts_),
    }
    for prefix, data in (("train", (images, labels)), ("val", validation)):
        result.update({f"{prefix}_{key}": value for key, value in metrics(best_model, *data).items()})
    print(f"{name}: H={width}, val_accuracy={result['val_accuracy']:.4f}", flush=True)
    return best_model, result, history


def plot_comparison(histories):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for history in histories:
        for axis, metric in zip(axes, ("loss", "accuracy")):
            for split in ("train", "val"):
                axis.plot(
                    [row["epoch"] for row in history],
                    [row[f"{split}_{metric}"] for row in history],
                    label=f"{history[0]['name']} {split}",
                )
            axis.set(xlabel="Epoch", ylabel=metric)
            axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT / "comparison.png", dpi=140)
    plt.close(figure)


def main():
    images, labels = fetch_openml(
        "mnist_784", version=1, as_frame=False, return_X_y=True, data_home="data",
        parser="liac-arff",
    )
    images = images.astype(np.float32) / 255.0
    labels = labels.astype(np.int64)
    # OpenML mnist_784: первые 60 000 — официальный train, последние 10 000 — test.
    train_images, val_images, train_labels, val_labels = train_test_split(
        images[:60000], labels[:60000], test_size=6000,
        stratify=labels[:60000], random_state=SEED,
    )
    validation = (val_images, val_labels)
    test = (images[60000:], labels[60000:])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "name", "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
        ])
        writer.writeheader()
        results = []
        for width in range(1, MAX_WIDTH + 1):
            model, full, full_history = train(
                f"search_{width}", width, "relu", train_images, train_labels, validation, writer,
            )
            results.append(full.copy())
            if full["val_accuracy"] >= TARGET_ACCURACY:
                break
        validation_passed = full["val_accuracy"] >= TARGET_ACCURACY
        full["name"] = "full_relu"
        for row in full_history:
            row["name"] = "full_relu"
        full.update({f"test_{key}": value for key, value in metrics(model, *test).items()})
        subset = np.random.default_rng(SEED).choice(len(train_labels), 20000, replace=False)
        small_model, small, small_history = train(
            "subset_20k_tanh", width, "tanh", train_images[subset], train_labels[subset],
            validation, writer,
        )
        small.update({f"test_{key}": value for key, value in metrics(small_model, *test).items()})
    results.extend((full, small))
    with (OUTPUT / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(full))
        writer.writeheader()
        writer.writerows(results)
    plot_comparison((full_history, small_history))
    print(f"Test accuracy: full={full['test_accuracy']:.4f}, tanh/20k={small['test_accuracy']:.4f}")
    print(f"Разность accuracy (tanh/20k − full): {small['test_accuracy'] - full['test_accuracy']:+.4f}")
    if not validation_passed or full["test_accuracy"] < TARGET_ACCURACY:
        raise SystemExit("Условие 97% не выполнено. См. results/lab2/summary.csv и параметры поиска.")


if __name__ == "__main__":
    main()
