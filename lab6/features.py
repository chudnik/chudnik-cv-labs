"""Акустические признаки и сравнение голосов VoxCeleb1."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import dct, rfft, rfftfreq

from lab6.download import prepare
from speech_audio import HOP, RATE, WINDOW, frames, noisy, read_audio
import matplotlib.pyplot as plt

DATA = Path("data/lab6")
OUT = Path("results/lab6")
FFT = 512
FREQ = rfftfreq(FFT, 1 / RATE)


def mel_bank():
    # 42 узла на равномерной мел-шкале задают 40 перекрывающихся треугольников.
    mel_max = 2595 * np.log10(1 + RATE / 1400)
    hz = 700 * (10 ** (np.linspace(0, mel_max, 42) / 2595) - 1)
    left, center, right = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    return np.maximum(0, np.minimum((FREQ - left) / (center - left),
                                    (right - FREQ) / (right - center)))


BANK = mel_bank()


def power(x):
    return np.abs(rfft(frames(x) * np.hamming(WINDOW), n=FFT)) ** 2 / FFT


def extract(x):
    emphasized = x.copy()
    emphasized[1:] -= 0.97 * x[:-1]
    spectrum = power(emphasized)
    mfb = np.log(np.maximum(spectrum @ BANK.T, 1e-12))
    mfcc = dct(mfb, type=2, norm="ortho", axis=1)[:, :20]
    return spectrum, mfb, mfcc


def local_cmvn(features):
    # На краях берём только существующие кадры. Статистики считаем по столбцам.
    i = np.arange(len(features))
    start, stop = np.maximum(0, i - 150), np.minimum(len(i), i + 150)

    def average(values):
        sums = np.vstack([np.zeros(values.shape[1]), values.cumsum(axis=0)])
        return (sums[stop] - sums[start]) / (stop - start)[:, None]

    mean = average(features)
    variance = np.maximum(average(features ** 2) - mean ** 2, 0)
    return (features - mean) / np.sqrt(variance + 1e-8)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def analyze(name, x):
    sf.write(OUT / f"{name}.wav", x, RATE, subtype="FLOAT")
    original = power(x)
    spectrum, mfb, mfcc = extract(x)
    norm_mfb, norm_mfcc = local_cmvn(mfb), local_cmvn(mfcc)
    np.savez_compressed(OUT / f"{name}.npz", mfb=mfb, mfcc=mfcc,
                        norm_mfb=norm_mfb, norm_mfcc=norm_mfcc)
    fig, axes = plt.subplots(7, 1, figsize=(11, 15), layout="constrained")
    axes[0].plot(np.arange(len(x)) / RATE, x, lw=0.5)
    axes[0].set(title=f"Осциллограмма • {name}", ylabel="Амплитуда", xlim=(0, len(x) / RATE))

    def heat(ax, matrix, title, limits=None):
        low, high = limits or (None, None)
        bottom, top = (0, RATE / 2) if limits else (-0.5, matrix.shape[1] - 0.5)
        image = ax.imshow(matrix.T, aspect="auto", origin="lower", vmin=low, vmax=high,
                          extent=(0, len(x) / RATE, bottom, top), interpolation="nearest")
        ax.set(title=title, ylabel="Гц" if limits else "Компонента")
        fig.colorbar(image, ax=ax)

    peak = 10 * np.log10(max(original.max(), spectrum.max(), 1e-12))
    for ax, values, title in zip(axes[1:3], (original, spectrum), ("до", "после")):
        heat(ax, 10 * np.log10(values + 1e-12), f"Спектрограмма {title} преэмфазиса, дБ",
             (peak - 90, peak))
    heat(axes[3], mfb, "Логарифмы энергий мел-фильтров")
    heat(axes[4], mfcc, "MFCC")
    heat(axes[5], norm_mfb, "Локальная нормализация log-MFB")
    heat(axes[6], norm_mfcc, "Локальная нормализация MFCC")
    axes[-1].set_xlabel("Время, с")
    save(fig, name)

    def fraction(values):
        return 100 * values[:, FREQ >= 4000].sum() / values.sum()

    return fraction(original), fraction(spectrum)


def distributions():
    fig, axes = plt.subplots(4, 3, figsize=(12, 10), layout="constrained")
    groups = []
    paths = []
    for group in ("male", "female"):
        files = sorted((DATA / "vox" / group).glob("*.wav"))
        if len(files) != 10:
            raise ValueError(f"В vox/{group} требуется 10 WAV разных дикторов, найдено {len(files)}")
        paths.extend(files)
        chunks = []
        for path in files:
            _, mfb, mfcc = extract(read_audio(path))
            chunks.append(np.column_stack((mfb[:, :3], mfcc[:, :3])))
        groups.append(np.vstack(chunks))
    (OUT / "voices.txt").write_text("\n".join(map(str, paths)), encoding="utf-8")
    for j in range(6):
        bins = np.histogram_bin_edges(np.concatenate([g[:, j] for g in groups]), bins=50)
        for k, (group, label) in enumerate(zip(groups, ("Мужские", "Женские"))):
            ax = axes[2 * (j // 3) + k, j % 3]
            ax.hist(group[:, j], bins=bins, density=True, color=("steelblue", "teal")[k])
            kind = "log-MFB" if j < 3 else "MFCC"
            ax.set(title=f"{label} • {kind} [{j % 3}]", ylabel="Плотность")
    save(fig, "histograms")
    return [g.mean(axis=0) for g in groups]


def main():
    prepare(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    clean = read_audio(DATA / "clean.wav")
    fig, ax = plt.subplots(figsize=(11, 3), layout="constrained")
    ax.plot(FREQ, BANK.T)
    ax.set(title="АЧХ 40 мел-фильтров", xlabel="Частота, Гц", ylabel="Усиление")
    save(fig, "bank")
    report = ["# Лабораторная № 6. Акустические признаки",
              "Цель работы — сравнить спектр и признаки одной фразы при разных уровнях шума.",
              "Для обеих смесей использована одна реализация белого шума. "
              "Частота 16 кГц, окно Хэмминга 25 мс, шаг 10 мс, БПФ на 512 точках. "
              "После фильтра y[n] = x[n] − 0,97x[n−1] вычислены 40 натуральных логарифмов "
              "энергий и 20 коэффициентов DCT-II, включая C0. Для каждого признака "
              "вычтено локальное среднее и выполнено деление на стандартное отклонение "
              "в окне до 300 кадров с регуляризацией дисперсии.",
              "![Банк фильтров](bank.png)"]
    shares = []
    for name, snr in (("clean", None), ("medium", 15), ("noisy", 0)):
        x = clean if snr is None else noisy(clean, snr, np.random.default_rng(42))
        before, after = analyze(name, x)
        shares.append(before)
        title = "Исходная запись" if snr is None else f"SNR {snr} дБ"
        report.extend([f"## {title}", f"![Признаки]({name}.png)",
                       f"Доля мощности от 4 кГц до 8 кГц до и после фильтра — "
                       f"{before:.2f}% и {after:.2f}% (изменение {after-before:+.2f} п. п.)."])
    male, female = distributions()
    report.extend(["## Распределения на VoxCeleb1", "![Плотности](histograms.png)",
                   "Для каждой группы объединены кадры десяти записей до нормализации. "
                   "Длинные записи вносят больший вклад.",
                   "## Выводы",
                   f"При SNR 0 дБ доля высоких частот до преэмфазиса изменилась относительно "
                   f"исходной записи на {shares[2]-shares[0]:+.2f} п. п. "
                   "Преэмфазис ослабляет низкие частоты и может подчеркнуть шум вместе с речью. "
                   "Локальное центрирование и масштабирование уменьшают влияние медленных "
                   "изменений уровня сигнала, но не удаляют сам шум."])
    for start, label in ((0, "log-MFB"), (3, "MFCC")):
        j = start + np.argmax(abs(male - female)[start:start + 3])
        report.append(f"Среди первых трёх {label} наибольшая разница средних у компоненты "
                      f"{j-start}. Мужские голоса — {male[j]:.3f}, женские — {female[j]:.3f}. "
                      "Сравнение относится только к выбранным записям.")
    (OUT / "report.md").write_text("\n\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
