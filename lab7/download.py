"""Подготовка независимых записей VoxConverse с эталонной разметкой."""

from io import BytesIO

import numpy as np
import soundfile as sf

from speech_audio import RATE, read_audio
from speech_download import download

CORPUS = ("https://huggingface.co/datasets/diarizers-community/voxconverse/resolve/"
          "3acfa1b45ca4b7419aee999d67d94c617f9c9d47/data/dev-00000-of-00005.parquet")
RIR = ("https://download.pytorch.org/torchaudio/tutorial-assets/"
       "Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo-8000hz.wav")
SPLITS = ("train", "dev", "test")


def save_audio(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    sf.write(part, samples, RATE, format="WAV", subtype="FLOAT")
    part.replace(path)


def examples(parquet):
    import pyarrow.parquet as pq

    # Одна строка — одна запись. Ограничиваем длину графиков и расход памяти.
    for index, batch in enumerate(pq.ParquetFile(parquet).iter_batches(batch_size=1)):
        row = batch.to_pylist()[0]
        x = read_audio(BytesIO(row["audio"]["bytes"]))[:60 * RATE]
        if len(x) < 5 * RATE:
            continue
        duration = len(x) / RATE
        intervals = []
        active = np.zeros(len(x), dtype=bool)
        for start, end in zip(row["timestamps_start"], row["timestamps_end"], strict=True):
            start, end = max(start, 0), min(end, duration)
            if start < end:
                intervals.append((start, end))
                active[round(start * RATE):round(end * RATE)] = True
        # Нужны оба класса. Пересечения реплик считаются речью только один раз.
        if 0.1 <= active.mean() <= 0.98:
            yield f"vox_dev_0_{index:03d}", x, intervals


def ready(folder):
    files = list(folder.glob("*.wav"))
    return bool(files) and all(
        p.with_suffix(".rttm").exists() or p.with_suffix(".txt").exists()
        for p in files if p.stem.startswith("vox_dev_0_") and folder.name != "train"
    )


def prepare(data):
    if not (data / "rir.wav").exists():
        raw = download(RIR, data / "voices.wav", audio=True)
        # Полезная часть отклика VOiCES по примеру torchaudio.
        impulse = read_audio(raw)[round(1.01 * RATE):round(1.30 * RATE)]
        save_audio(data / "rir.wav", impulse)

    if all(ready(data / split) for split in SPLITS):
        return
    parquet = download(CORPUS, data / "dev-00000-of-00005.parquet",
                       sha256="f36c54412f0ac9cfe7ec2682e27f70f3e3df63d8e2b8f288d4f62341a595917d")
    # Фиксированный порядок даже при частично подготовленной выборке.
    records = examples(parquet)
    for split in SPLITS:
        folder = data / split
        record = next(records, None)
        if record is None:
            raise ValueError("В части VoxConverse недостаточно записей с речью и паузами")
        if ready(folder):
            continue
        name, samples, intervals = record
        folder.mkdir(parents=True, exist_ok=True)
        lines = [f"SPEAKER {name} 1 {start:.6f} {end-start:.6f} <NA> <NA> speech <NA> <NA>"
                 for start, end in intervals]
        # WAV появляется последним, поэтому прерванная подготовка повторится.
        rttm = folder / f"{name}.rttm"
        if not rttm.exists() and not rttm.with_suffix(".txt").exists():
            part = rttm.with_suffix(".rttm.part")
            part.write_text("\n".join(lines) + "\n", encoding="utf-8")
            part.replace(rttm)
        wav = folder / f"{name}.wav"
        if not wav.exists():
            save_audio(wav, samples)
