"""Скачивает исходные файлы в кэш и распаковывает проверенные ZIP.
Незавершённые загрузки не используются как готовые данные.
"""

import os
import shutil
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download"
ROBOFLOW = "https://api.roboflow.com/fit3146/pears-8p46p/8/yolov8"


def fetch(url: str, target: Path) -> Path:
    if target.is_file() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            with session.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with temporary.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        file.write(chunk)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def unpack(archive: Path, target: Path) -> None:
    if target.is_dir():
        return
    with TemporaryDirectory(dir=target.parent) as temp, ZipFile(archive) as zip_file:
        root = Path(temp) / "dataset"
        root.mkdir()
        for member in zip_file.infolist():
            file = root / member.filename
            if (not file.resolve().is_relative_to(root.resolve())
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Недопустимый путь в ZIP: {member.filename}")
            if not member.is_dir():
                file.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, file.open("wb") as output:
                    shutil.copyfileobj(source, output)
        root.rename(target)


def kaggle_folder(raw: Path, source: str, dataset: str, download: bool) -> Path:
    folder = raw / source
    if not folder.exists() and download:
        archive = fetch(f"{KAGGLE}/{dataset}?datasetVersionNumber=1", raw / f"{source}.zip")
        unpack(archive, folder)
    return folder


def roboflow_folder(raw: Path, download: bool) -> Path:
    folder = raw / "roboflow"
    archive = raw / "roboflow-v8.zip"
    key = os.environ.get("ROBOFLOW_API_KEY")
    if folder.is_dir():
        return folder
    if not archive.is_file() and download and key:
        response = requests.get(ROBOFLOW, params={"api_key": key}, timeout=30)
        if not response.ok:
            raise RuntimeError(f"Roboflow вернул HTTP {response.status_code}")
        fetch(response.json()["export"]["link"], archive)
    if archive.is_file():
        unpack(archive, folder)
    return folder
