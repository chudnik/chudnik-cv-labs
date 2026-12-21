"""Выбор десяти дикторов каждого пола из локальной копии VoxCeleb1."""

import argparse
import csv
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="Каталог с подкаталогами idXXXXX")
    parser.add_argument("metadata", type=Path, help="Таблица vox1_meta.csv")
    args = parser.parse_args()
    target = Path("data/lab6/vox")
    selected = {"m": {}, "f": {}}
    with args.metadata.open(encoding="utf-8-sig") as file:
        header = file.readline()
        delimiter = "\t" if "\t" in header else ","
        columns = [s.strip().lower() for s in next(csv.reader([header], delimiter=delimiter))]
        gender = columns.index("gender")
        for row in csv.reader(file, delimiter=delimiter):
            if len(row) <= gender:
                continue
            speaker, sex = row[0].strip(), row[gender].strip().lower()
            if sex not in selected or len(selected[sex]) == 10 or not speaker.startswith("id"):
                continue
            if not speaker[2:].isdigit():
                continue
            source = min((args.wav / speaker).rglob("*.wav"), default=None)
            if source:
                selected[sex][speaker] = source
            if all(len(group) == 10 for group in selected.values()):
                break

    if any(len(group) != 10 for group in selected.values()):
        raise ValueError("Недостаточно дикторов. Проверьте путь к wav и столбец Gender (m/f).")
    if target.exists() and any(target.rglob("*.wav")):
        raise FileExistsError(f"В {target} уже есть записи. Выборка оставлена без изменений.")
    with_paths = []
    for sex, name in (("m", "male"), ("f", "female")):
        folder = target / name
        folder.mkdir(parents=True, exist_ok=True)
        for speaker, source in selected[sex].items():
            shutil.copyfile(source, folder / f"{speaker}.wav")
            with_paths.append(f"{name}\t{speaker}\t{source}")
    (target / "sources.tsv").write_text("\n".join(with_paths) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
