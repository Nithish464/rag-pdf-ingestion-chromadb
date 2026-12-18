import hashlib
from pathlib import Path

import requests


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def download(url: str, dest: str | Path, retries: int = 3) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for part in r.iter_content(1 << 20):
                        f.write(part)
            return dest
        except requests.RequestException as e:  # exponential backoff
            last = e
            import time
            time.sleep(2 ** attempt)
    raise RuntimeError(f"download failed after {retries} tries: {last}")
