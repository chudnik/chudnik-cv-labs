"""Загрузка исходных данных с проверкой целостности и повторными попытками."""

import hashlib
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from http.client import HTTPException

import soundfile as sf


def download(url, target, *, sha256=None, audio=False):
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        part = None
        try:
            print(f"Загрузка {target}...", flush=True)
            request = Request(url, headers={"User-Agent": "speech-labs/1.0"})
            with urlopen(request, timeout=90) as response, NamedTemporaryFile(
                dir=target.parent, delete=False
            ) as file:
                part = Path(file.name)
                digest = hashlib.sha256()
                while block := response.read(1024 * 1024):
                    file.write(block)
                    digest.update(block)
                expected = response.headers.get("Content-Length")
                if not file.tell() or (expected and int(expected) != file.tell()):
                    raise ValueError("Неполный файл")
            if sha256 and digest.hexdigest() != sha256:
                raise ValueError("Не совпадает SHA-256")
            if audio and sf.info(part).frames <= 0:
                raise ValueError("Пустая аудиозапись")
            part.replace(target)
            return target
        except (OSError, HTTPException, RuntimeError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Не удалось загрузить {target} из {url}: {error}") from error
            time.sleep(2 ** attempt)
        finally:
            if part is not None:
                part.unlink(missing_ok=True)
