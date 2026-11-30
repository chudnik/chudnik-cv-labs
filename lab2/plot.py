#!/usr/bin/env python3
"""Построение графиков по CSV, созданным программой mnist_lab."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    if len(sys.argv) != 1:
        raise SystemExit(f"Использование: python {sys.argv[0]}")
    directory = Path("results")
    histories = sorted(directory.glob("*_history.csv"))
    if not histories:
        raise SystemExit(f"В {directory} нет файлов *_history.csv")
    for path in histories:
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            continue
        epochs = [int(row["epoch"]) for row in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric in zip(axes, ("loss", "accuracy")):
            for dataset in ("train", "val"):
                ax.plot(epochs, [float(row[f"{dataset}_{metric}"]) for row in rows], label=dataset)
            ax.set_title(metric)
            ax.set_xlabel("epoch")
            ax.legend()
        fig.suptitle(path.stem.removesuffix("_history"))
        fig.tight_layout()
        fig.savefig(path.with_name(path.name.replace("_history.csv", "_curves.png")), dpi=140)
        plt.close(fig)
    print(f"Графики сохранены: {directory}")


if __name__ == "__main__":
    main()
