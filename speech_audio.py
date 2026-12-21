"""Общие операции для лабораторных № 6 и 7."""

import math

import matplotlib
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

matplotlib.use("Agg")
RATE = 16000
WINDOW = 400  # 25 мс
HOP = 160     # 10 мс


def read_audio(path):
    samples, rate = sf.read(path, always_2d=True)
    x = samples.mean(axis=1)
    if not x.size or not np.isfinite(x).all() or not np.any(x):
        raise ValueError(f"{path}: пустой, повреждённый или нулевой сигнал")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // divisor, rate // divisor)
    return x


def frames(x):
    # Последнее окно дополняем нулями только до следующего полного шага.
    padding = WINDOW - len(x) if len(x) < WINDOW else (WINDOW - len(x)) % HOP
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, padding)), WINDOW)[::HOP]


def noisy(x, snr_db, rng):
    noise = rng.standard_normal(len(x))
    scale = np.linalg.norm(x) / np.linalg.norm(noise) * 10 ** (-snr_db / 20)
    return x + scale * noise
