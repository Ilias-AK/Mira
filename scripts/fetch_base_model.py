"""Скачать основную модель Миры (runs/main/dialogue/best.pt) с GitHub и сверить SHA-256.

Модель весит 247 МБ, а GitHub не принимает файлы больше 100 МБ, поэтому она лежит частями на ветке
`base-model` того же репозитория. Скрипт берёт части через git (если проект склонирован), иначе
по прямым ссылкам raw.githubusercontent.com, склеивает и проверяет контрольную сумму.

    python scripts/fetch_base_model.py            # Windows: .venv\\Scripts\\python scripts\\fetch_base_model.py
"""
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "runs" / "main" / "dialogue" / "best.pt"
SHA256 = "932be8b4d5c6a3a9b8ce3c820a8f8b21d54dae4a58540a57c5adce7794eeba86"
SIZE = 246_609_987
PARTS = ["best.pt.part0", "best.pt.part1", "best.pt.part2"]
BRANCH = "base-model"
RAW = "https://raw.githubusercontent.com/Ilias-AK/mira/" + BRANCH + "/"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def via_git():
    try:
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", BRANCH], cwd=ROOT, check=True)
        return [subprocess.run(["git", "show", f"FETCH_HEAD:{p}"], cwd=ROOT, check=True,
                               capture_output=True).stdout for p in PARTS]
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Через git не вышло ({exc}), качаю по ссылкам…")
        return None


def via_http():
    blobs = []
    for p in PARTS:
        print(f"  {RAW}{p}")
        with urllib.request.urlopen(RAW + p, timeout=120) as r:
            blobs.append(r.read())
    return blobs


def main():
    if TARGET.is_file() and TARGET.stat().st_size == SIZE and sha256(TARGET) == SHA256:
        print(f"Модель уже на месте и совпадает: {TARGET}")
        return 0
    print("Скачиваю основную модель Миры (247 МБ)…")
    blobs = via_git() or via_http()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    tmp = TARGET.with_suffix(".pt.tmp")
    with open(tmp, "wb") as f:
        for b in blobs:
            f.write(b)
    got = sha256(tmp)
    if tmp.stat().st_size != SIZE or got != SHA256:
        tmp.unlink()
        print(f"ОШИБКА: контрольная сумма не совпала ({got}). Файл не сохранён, запустите ещё раз.")
        return 1
    tmp.replace(TARGET)
    print(f"Готово: {TARGET} ({SIZE} байт, SHA-256 совпадает)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
