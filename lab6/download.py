"""Автоматическая подготовка чистой речи и выборки VoxCeleb1."""

import csv
import re

import soundfile as sf

from speech_audio import RATE, read_audio
from speech_download import download

VOX = ("https://huggingface.co/datasets/sdialog/voices-voxceleb1/resolve/"
       "653d96c8912c116a4bb9abae2014641b9d51b011/")


def prepare(data):
    clean = data / "clean.wav"
    if not clean.exists():
        source = download("https://librosa.org/data/audio/5703-47212-0000.ogg",
                          data / "5703-47212-0000.ogg", audio=True,
                          sha256="a284612b46af0535f7e1873758c4387bb8369f6dbbe192ffdec1f171108f98dd")
        tmp = data / "clean.part.wav"
        sf.write(tmp, read_audio(source), RATE)
        tmp.replace(clean)

    root = data / "vox"
    for gender, group in (("m", "male"), ("f", "female")):
        folder = root / group
        existing = {p.stem for p in folder.glob("*.wav")}
        if len(existing) >= 10:
            continue
        meta = download(VOX + "metadata.csv", root / "metadata.csv")
        with meta.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                speaker = row["id"]
                if row["gender"] != gender or not re.fullmatch(r"id[0-9]+", speaker):
                    continue
                if speaker in existing:
                    continue
                download(f"{VOX}audio/{speaker}.wav", folder / f"{speaker}.wav", audio=True)
                existing.add(speaker)
                if len(existing) == 10:
                    break
