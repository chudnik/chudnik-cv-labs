"""Детектор речевой активности по энергии кадров и трёхкомпонентной GMM."""

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import fftconvolve
from sklearn.mixture import GaussianMixture

from lab7.download import prepare
from speech_audio import HOP, RATE, WINDOW, frames, noisy, read_audio
import matplotlib.pyplot as plt

DATA = Path("data/lab7")
OUT = Path("results/lab7")
METRICS = ("FRR", "FAR", "Precision", "Recall")


def reference(path, times, duration):
    # При наличии только меток Audacity переводим их в RTTM и читаем единым способом.
    rttm = path.with_suffix(".rttm")
    if not rttm.exists():
        lines = []
        for line in path.with_suffix(".txt").read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                start, end = map(float, line.split()[:2])
                lines.append(f"SPEAKER {path.stem} 1 {start:.6f} {end-start:.6f} "
                             "<NA> <NA> voice <NA> <NA>")
        rttm = OUT / path.parent.name / rttm.name
        rttm.parent.mkdir(exist_ok=True)
        rttm.write_text("\n".join(lines) + "\n", encoding="utf-8")

    labels = np.zeros(len(times), dtype=bool)
    for line in rttm.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields or fields[0] != "SPEAKER" or fields[1] != path.stem:
            continue
        start, length = map(float, fields[3:5])
        if not (0 <= start < duration and length > 0 and start + length <= duration + 0.01):
            raise ValueError(f"{rttm}: проверьте границы интервала {line}")
        labels |= (times >= start) & (times < start + length)
    if not labels.any() or labels.all():
        raise ValueError(f"{rttm}: нужны и речь, и паузы для {path.stem}")
    return labels


def features(x):
    energy = np.sum(frames(x) ** 2, axis=1)
    if energy.std() == 0:
        raise ValueError("Энергия всех кадров одинакова")
    return ((energy - energy.mean()) / energy.std())[:, None]


def centers(x):
    return (np.arange(len(frames(x))) * HOP + WINDOW / 2) / RATE


def variants(raw):
    # Продлеваем граничные значения, чтобы не обрезать речь на концах записи.
    def close(mask):
        return minimum_filter1d(maximum_filter1d(mask, 21, mode="nearest"), 21, mode="nearest")

    def opening(mask):
        return maximum_filter1d(minimum_filter1d(mask, 11, mode="nearest"), 11, mode="nearest")

    closed = close(raw)
    return {"raw": raw, "close": closed, "open": opening(raw), "both": opening(closed)}


def metrics(truth, predicted):
    tp = np.count_nonzero(truth & predicted)
    fn = np.count_nonzero(truth & ~predicted)
    fp = np.count_nonzero(~truth & predicted)
    tn = np.count_nonzero(~truth & ~predicted)
    return fn / (tp + fn), fp / (tn + fp), tp / max(tp + fp, 1), tp / (tp + fn)


def choose_threshold(truth, scores):
    rows = []
    for threshold in np.arange(1, 100) / 100:
        values = metrics(truth, scores < threshold)
        rows.append((threshold, *values, (values[0] + values[1]) / 2))
    np.savetxt(OUT / "thresholds.csv", rows, delimiter=",", fmt="%.6f",
               header="threshold,FRR,FAR,precision,recall,balanced_error", comments="")
    return min(rows, key=lambda row: (row[-1], abs(row[0] - 0.5)))[0]


def visualize(folder, x, times, truth, scores, masks):
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "frames.csv", np.column_stack([times, scores, truth, *masks.values()]),
               header="time_s,p_non_speech,reference,raw,close,open,both",
               fmt=["%.6f", "%.9f"] + ["%d"] * 5, comments="", delimiter=",")
    fig, axes = plt.subplots(5, 1, figsize=(12, 7), sharex=True, layout="constrained")
    axes[0].plot(np.arange(len(x)) / RATE, x, lw=0.4, color="grey")
    overlay = axes[0].twinx()
    overlay.step(times, truth.astype(int), where="mid", label="Эталон")
    overlay.step(times, masks["both"].astype(int), where="mid", label="Детектор", ls="--")
    overlay.legend(loc="upper right", ncol=2)
    axes[0].set(ylabel="Амплитуда", xlim=(0, len(x) / RATE))
    titles = ["Без коррекции", "Замыкание", "Размыкание", "Обе операции"]
    for ax, mask, title in zip(axes[1:], masks.values(), titles):
        ax.fill_between(times, 0, truth.astype(int), step="mid", alpha=0.2)
        ax.step(times, mask.astype(int), where="mid", color="darkorange")
        ax.set(yticks=[0, 1], ylabel=title)
    axes[-1].set_xlabel("Время, с")
    fig.savefig(folder / "activity.png", dpi=150)
    plt.close(fig)


def distorted(x, rir, rng):
    yield "clean", x
    # Компенсируем задержку прямого звука, сохраняя временную сетку эталона.
    delay = np.argmax(abs(rir))
    yield "reverb", fftconvolve(x, rir)[delay:delay + len(x)]
    for snr in (20, 10, 0):
        yield f"snr{snr}", noisy(x, snr, rng)


def main():
    prepare(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "dev", "test"):
        splits[split] = sorted((DATA / split).glob("*.wav"))
        if not splits[split]:
            raise ValueError(f"Нет WAV в {DATA / split}")

    train = np.vstack([features(read_audio(path)) for path in splits["train"]])
    model = GaussianMixture(n_components=3, n_init=5, max_iter=300, random_state=42).fit(train)
    if not model.converged_:
        raise RuntimeError("EM не сошёлся. Проверьте обучающие записи.")
    silence = model.means_[:, 0].argmin()

    def score(x):
        return model.predict_proba(features(x))[:, silence]

    labels, scores = [], []
    for path in splits["dev"]:
        x = read_audio(path)
        labels.append(reference(path, centers(x), len(x) / RATE))
        scores.append(score(x))
    threshold = choose_threshold(np.concatenate(labels), np.concatenate(scores))

    rir = read_audio(DATA / "rir.wav")
    rir /= np.linalg.norm(rir)
    rng = np.random.default_rng(42)
    groups = {}
    plots = []
    for path in splits["test"]:
        x = read_audio(path)
        times = centers(x)
        truth = reference(path, times, len(x) / RATE)
        for condition, signal in distorted(x, rir, rng):
            probability = score(signal)
            masks = variants(probability < threshold)
            folder = OUT / "plots" / path.stem / condition
            visualize(folder, signal, times, truth, probability, masks)
            plots.append(f"### {path.stem} • {condition}\n\n"
                         f"![Разметка]({folder.relative_to(OUT).as_posix()}/activity.png)")
            for method, mask in masks.items():
                groups.setdefault((condition, method), []).append((truth, mask))

    results = {}
    rows = ["condition,method,threshold," + ",".join(METRICS)]
    table = ["| Условие | Обработка | FRR | FAR | Precision | Recall |",
             "|---|---|---:|---:|---:|---:|"]
    for key, pairs in groups.items():
        values = metrics(*(np.concatenate(column) for column in zip(*pairs)))
        results[key] = (values[0] + values[1]) / 2
        rows.append(",".join([*key, f"{threshold:.2f}", *(f"{v:.6f}" for v in values)]))
        table.append("| " + " | ".join([*key, *(f"{v:.2%}" for v in values)]) + " |")
    (OUT / "metrics.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    baseline = results["clean", "both"]
    report = ["# Лабораторная № 7. Детектор речевой активности",
              "Цель — оценить разделение речи и пауз по энергии и влияние искажений.",
              "Для каждой записи энергия прямоугольных кадров 25 мс с шагом 10 мс "
              "стандартизована по всей записи. На train методом EM обучены три гауссиана. "
              f"Их средние — {', '.join(f'{v:.4f}' for v in sorted(model.means_[:, 0]))}. "
              "Компонента с минимальным средним соответствует паузам. "
              f"Кадр считается речевым при P(пауза) < {threshold:.2f}. "
              "Порог минимизирует (FRR + FAR)/2 на dev до коррекции.",
              "Эталон определён в центре кадра по RTTM. FRR — доля пропусков среди "
              "речевых кадров, FAR — доля ложных срабатываний среди пауз. "
              "При отсутствии положительных решений Precision принят равным нулю. "
              "Все тестовые кадры объединены по условиям. Замыкание (close, 21 кадр) "
              "заполняет короткие паузы, размыкание (open, 11 кадров) удаляет короткие "
              "срабатывания. В both замыкание выполнено первым.",
              "\n".join(table), "## Выводы",
              f"На чистом тесте средняя ошибка двух классов после обеих операций "
              f"составила {baseline:.2%}. Изменение относительно исходной разметки "
              f"детектора — {(baseline-results['clean', 'raw'])*100:+.2f} п. п."]
    for condition, title in (("reverb", "Свёртка с импульсным откликом"),
                             ("snr20", "АБГШ 20 дБ"), ("snr10", "АБГШ 10 дБ"), ("snr0", "АБГШ 0 дБ")):
        change = results[condition, "both"] - baseline
        report.append(f"{title} — изменение средней ошибки после коррекции "
                      f"относительно чистого теста {change*100:+.2f} п. п.")
    report.extend(["## Осциллограммы и разметка", "Голубая заливка обозначает эталон.", *plots])
    (OUT / "report.md").write_text("\n\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
