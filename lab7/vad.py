"""Детектор речевой активности по энергии кадров и трёхкомпонентной GMM."""

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import fftconvolve
from sklearn.mixture import GaussianMixture

from lab7.download import prepare
from speech_audio import RATE, frame_times, frames, noisy, read_audio
import matplotlib.pyplot as plt

DATA = Path("data/lab7")
OUT = Path("results/lab7")
METRICS = ("FRR", "FAR", "Precision", "Recall")
CONDITIONS = {"clean": "Исходная запись", "reverb": "Реверберация",
              "snr20": "Шум 20 дБ", "snr10": "Шум 10 дБ", "snr0": "Шум 0 дБ"}
METHODS = {"raw": "Без коррекции", "close": "Замыкание",
           "open": "Размыкание", "both": "Замыкание и размыкание"}


def reference(path, times, duration):
    # При наличии только меток Audacity переводим их в RTTM и читаем единым способом.
    rttm = path.with_suffix(".rttm")
    if not rttm.exists():
        lines = []
        txt = path.with_suffix(".txt")
        if not txt.exists():
            raise ValueError(f"Нет эталона для {path}. Нужен {rttm.name} или {txt.name}.")
        for line in txt.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                start, end = map(float, line.split()[:2])
                lines.append(f"SPEAKER {path.stem} 1 {start:.6f} {end-start:.6f} "
                             "<NA> <NA> voice <NA> <NA>")
        rttm = OUT / path.parent.name / rttm.name
        rttm.parent.mkdir(exist_ok=True)
        rttm.write_text("\n".join(lines) + "\n", encoding="utf-8")

    labels = np.zeros(len(times), dtype=bool)
    intervals = []
    for line in rttm.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        if len(fields) < 5:
            raise ValueError(f"{rttm}: неполная строка {line}")
        if fields[1] != path.stem:
            continue
        start, length = map(float, fields[3:5])
        if not (0 <= start < duration and length > 0 and start + length <= duration + 0.01):
            raise ValueError(f"{rttm}: проверьте границы интервала {line}")
        labels |= (times >= start) & (times < start + length)
        intervals.append(f"{start:.6f}\t{min(start + length, duration):.6f}\tspeech")
    if not labels.any() or labels.all():
        raise ValueError(f"{rttm}: нужны и речь, и паузы для {path.stem}")
    # Audacity принимает начало и конец, а в RTTM указаны начало и длительность.
    review = OUT / "audacity" / path.parent.name
    review.mkdir(parents=True, exist_ok=True)
    (review / f"{path.stem}.txt").write_text("\n".join(intervals) + "\n", encoding="utf-8")
    return labels


def features(x):
    """Сумма квадратов амплитуд даёт одно число на кадр."""
    energy = np.sum(frames(x) ** 2, axis=1)
    spread = energy.std()
    if spread == 0:
        raise ValueError("Энергия всех кадров одинакова")
    # У каждой записи своя средняя энергия. Модель ждёт таблицу с одним столбцом.
    normalized = (energy - energy.mean()) / spread
    return normalized.reshape(-1, 1)


def train_model(paths):
    energies = np.vstack([features(read_audio(path)) for path in paths])
    if len(np.unique(energies)) < 3:
        raise ValueError("Для трёх компонент нужны хотя бы три разные энергии кадров.")
    model = GaussianMixture(n_components=3, n_init=5, max_iter=300, random_state=42)
    model.fit(energies)
    if not model.converged_:
        raise RuntimeError("EM не сошёлся. Проверьте обучающие записи.")
    return model


def pause_probability(model, x):
    # predict_proba даёт три вероятности на кадр. Порядок компонент заранее неизвестен.
    quietest = model.means_[:, 0].argmin()
    probabilities = model.predict_proba(features(x))
    return probabilities[:, quietest]


def variants(raw):
    # Продлеваем граничные значения, чтобы не обрезать речь на концах записи.
    def close(mask):
        expanded = maximum_filter1d(mask, 21, mode="nearest")
        return minimum_filter1d(expanded, 21, mode="nearest")

    def opening(mask):
        shrunk = minimum_filter1d(mask, 11, mode="nearest")
        return maximum_filter1d(shrunk, 11, mode="nearest")

    closed = close(raw)
    return {"raw": raw, "close": closed, "open": opening(raw), "both": opening(closed)}


def metrics(truth, predicted):
    tp = np.count_nonzero(truth & predicted)
    fn = np.count_nonzero(truth & ~predicted)
    fp = np.count_nonzero(~truth & predicted)
    tn = np.count_nonzero(~truth & ~predicted)
    missed = fn / (tp + fn)              # Доля пропущенной речи, FRR
    false_alarm = fp / (tn + fp)         # Доля пауз, принятых за речь, FAR
    precision = tp / max(tp + fp, 1)     # Сколько «речи» детектора верно
    recall = tp / (tp + fn)              # Сколько реальной речи найдено
    return missed, false_alarm, precision, recall


def choose_threshold(truth, scores):
    rows = []
    for threshold in np.arange(1, 100) / 100:
        values = metrics(truth, scores < threshold)
        rows.append((threshold, *values, (values[0] + values[1]) / 2))
    np.savetxt(OUT / "thresholds.csv", rows, delimiter=",", fmt="%.6f",
               header="threshold,FRR,FAR,precision,recall,balanced_error", comments="")
    # При равной средней ошибке берём порог ближе к 0,5.
    best = min(rows, key=lambda row: (row[-1], abs(row[0] - 0.5)))[0]
    data = np.array(rows)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.plot(data[:, 0], 100 * data[:, 1], label="Пропуски речи")
    ax.plot(data[:, 0], 100 * data[:, 2], label="Ложные срабатывания")
    ax.plot(data[:, 0], 100 * data[:, -1], color="#24364a", lw=2.5, label="Средняя ошибка")
    ax.axvline(best, ls="--", color="teal", label=f"Выбран порог {best:.2f}")
    ax.set(title="Подбор порога на проверочной выборке", ylabel="Ошибка, %",
           xlabel="Порог вероятности паузы", xlim=(0, 1), ylim=(0, 102))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    fig.savefig(OUT / "threshold.png", dpi=150)
    plt.close(fig)
    return best


def visualize(folder, x, times, truth, scores, masks, threshold):
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "frames.csv", np.column_stack([times, scores, truth, *masks.values()]),
               header="time_s,p_non_speech,reference,raw,close,open,both",
               fmt=["%.6f", "%.9f"] + ["%d"] * 5, comments="", delimiter=",")
    fig, axes = plt.subplots(6, 1, figsize=(13, 10), sharex=True, layout="constrained")
    fig.suptitle(f"{folder.parent.name} • {CONDITIONS[folder.name]}", weight="bold")
    axes[0].plot(np.arange(len(x)) / RATE, x, lw=0.4, color="grey")
    overlay = axes[0].twinx()
    overlay.step(times, truth.astype(int), where="mid", label="Эталон")
    overlay.step(times, masks["both"].astype(int), where="mid", label="Детектор", ls="--")
    overlay.legend(loc="upper left", bbox_to_anchor=(1, 1))
    overlay.set_yticks([0, 1])
    axes[0].set(ylabel="Амплитуда", xlim=(0, len(x) / RATE))
    axes[1].plot(times, scores, color="#355779", lw=1)
    axes[1].axhline(threshold, color="#bd442e", ls="--")
    axes[1].set(title=f"Вероятность паузы • ниже {threshold:.2f} считаем речью",
                ylim=(-0.05, 1.05), yticks=[0, 0.5, 1])
    for ax, (method, mask) in zip(axes[2:], masks.items()):
        # Отдельная полоса на каждый вид решения. Белые участки — верные паузы.
        for selection, color, label in (
            (truth & mask, "#107967", "Речь найдена"),
            (truth & ~mask, "#be3c40", "Пропуск"),
            (~truth & mask, "#e29c26", "Ложная тревога"),
        ):
            ax.fill_between(times, 0, selection.astype(int), step="mid", color=color,
                            linewidth=0, label=label)
        ax.set(title=METHODS[method], yticks=[], ylim=(0, 1))
    axes[2].legend(loc="upper left", bbox_to_anchor=(1, 1))
    axes[-1].set_xlabel("Время, с")
    fig.savefig(folder / "activity.png", dpi=150)
    plt.close(fig)


def distorted(x, rir, rng):
    yield "clean", x
    # Компенсируем задержку прямого звука, сохраняя временную сетку эталона.
    delay = np.argmax(abs(rir))
    yield "reverb", fftconvolve(x, rir)[delay:delay + len(x)]
    # Один и тот же шум на трёх уровнях. Меняется только амплитуда.
    seed = rng.integers(2**31 - 1)
    for snr in (20, 10, 0):
        yield f"snr{snr}", noisy(x, snr, np.random.default_rng(seed))


def main():
    prepare(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "dev", "test"):
        splits[split] = sorted((DATA / split).glob("*.wav"))
        if not splits[split]:
            raise ValueError(f"Нет WAV в {DATA / split}")

    # 1. Обучение без эталонной разметки.
    model = train_model(splits["train"])

    # 2. Сравнение с эталоном на dev. Тестовые записи пока не используем.
    labels, scores = [], []
    for path in splits["dev"]:
        x = read_audio(path)
        probability = pause_probability(model, x)
        labels.append(reference(path, frame_times(len(probability)), len(x) / RATE))
        scores.append(probability)
    threshold = choose_threshold(np.concatenate(labels), np.concatenate(scores))

    # 3. Один порог и одна модель для всех тестовых условий.
    rir = read_audio(DATA / "rir.wav")
    rir /= np.linalg.norm(rir)
    rng = np.random.default_rng(42)
    groups = {}
    plots = []
    for path in splits["test"]:
        x = read_audio(path)
        times = frame_times(len(frames(x)))
        truth = reference(path, times, len(x) / RATE)
        for condition, signal in distorted(x, rir, rng):
            probability = pause_probability(model, signal)
            masks = variants(probability < threshold)
            folder = OUT / "plots" / path.stem / condition
            visualize(folder, signal, times, truth, probability, masks, threshold)
            plots.append(f"### {path.stem} • {CONDITIONS[condition]}\n\n"
                         f"![Разметка]({folder.relative_to(OUT).as_posix()}/activity.png)")
            for method, mask in masks.items():
                groups.setdefault((condition, method), []).append((truth, mask))

    write_report(groups, model, threshold, plots, splits)
    print(f"Отчёт и графики готовы. Откройте {OUT / 'report.md'}")


def write_report(groups, model, threshold, plots, splits):
    results = {}
    rows = ["condition,method,threshold," + ",".join(METRICS)]
    table = ["| Условие | Обработка | FRR | FAR | Precision | Recall |",
             "|---|---|---:|---:|---:|---:|"]
    for key, pairs in groups.items():
        references, predictions = zip(*pairs)
        values = metrics(np.concatenate(references), np.concatenate(predictions))
        results[key] = (values[0] + values[1]) / 2
        rows.append(",".join([*key, f"{threshold:.2f}", *(f"{v:.6f}" for v in values)]))
        condition, method = key
        labels = [CONDITIONS[condition], METHODS[method]]
        table.append("| " + " | ".join([*labels, *(f"{v:.2%}" for v in values)]) + " |")
    (OUT / "metrics.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    baseline = results["clean", "both"]
    report = ["# Лабораторная № 7. Детектор речевой активности",
              "Цель — оценить разделение речи и пауз по энергии и влияние искажений.",
              "## 1. Данные и обучение",
              "\n".join(f"- {part} — {', '.join(p.name for p in paths)}" for part, paths in splits.items()),
              "Для каждой записи энергия прямоугольных кадров 25 мс с шагом 10 мс "
              "стандартизована по всей записи. На train методом EM обучены три гауссиана. "
              f"Их средние — {', '.join(f'{v:.4f}' for v in sorted(model.means_[:, 0]))}. "
              "Самая тихая компонента принята за паузы, две остальные — за речь.",
              "## 2. Как выбрали порог",
              f"Кадр считается речевым при P(пауза) < {threshold:.2f}. "
              "Порог минимизирует (FRR + FAR)/2 на dev до коррекции.",
              "![Зависимость ошибок от порога](threshold.png)",
              "## 3. Проверка на тестовых записях",
              "Эталон определён в центре кадра по RTTM. FRR — доля пропусков среди "
              "речевых кадров, FAR — доля ложных срабатываний среди пауз. "
              "Precision показывает, какая часть найденной речи верна, Recall — какую часть "
              "настоящей речи нашли. При отсутствии срабатываний Precision принят равным нулю. "
              "Все тестовые кадры объединены по условиям. Замыкание (close, 21 кадр) "
              "заполняет короткие паузы, размыкание (open, 11 кадров) удаляет короткие "
              "срабатывания. В both замыкание выполнено первым.",
              "В исходную запись шум не добавлялся. Естественный фон может присутствовать. "
              "Реверберация получена свёрткой с откликом помещения. Для трёх уровней "
              "шума использован один и тот же случайный сигнал разной мощности.",
              "\n".join(table), "## Выводы",
              f"На исходном тесте средняя ошибка двух классов после обеих операций "
              f"составила {baseline:.2%}. Изменение относительно исходной разметки "
              f"детектора — {(baseline-results['clean', 'raw'])*100:+.2f} п. п."]
    for condition, title in (("reverb", "Свёртка с импульсным откликом"),
                             ("snr20", "АБГШ 20 дБ"), ("snr10", "АБГШ 10 дБ"), ("snr0", "АБГШ 0 дБ")):
        change = results[condition, "both"] - baseline
        report.append(f"{title} — изменение средней ошибки после коррекции "
                      f"относительно исходного теста {change*100:+.2f} п. п.")
    report.extend(["## Осциллограммы и разметка",
                   "Верхние линии показывают эталон и итоговое решение. Внизу зелёный "
                   "означает найденную речь, белый — верную паузу, красный — пропуск, "
                   "жёлтый — ложную тревогу.", *plots])
    (OUT / "report.md").write_text("\n\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
