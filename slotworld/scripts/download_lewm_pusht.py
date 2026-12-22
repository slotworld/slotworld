"""Download the pinned official LeWM PushT archive, verify, and decompress.

Uses resumable HTTP ranges and only stdlib + the system zstd executable.
"""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import subprocess
import time
import urllib.request

REVISION = "655cd446b9929369d7d406001da85c15d1457850"
SIZE = 13136247974
SHA256 = "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"
URL = f"https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/{REVISION}/pusht_expert_train.h5.zst"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("PLANNING_DATA", Path(__file__).resolve().parents[1] / "data")) / "lewm_pusht")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    raw = args.root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "pusht_expert_train.h5.zst"
    parts = raw / "parts"
    parts.mkdir(exist_ok=True)
    chunk = 64 * 1024 * 1024
    count = (SIZE + chunk - 1) // chunk

    def fetch(i):
        start, end = i * chunk, min(SIZE, (i + 1) * chunk) - 1
        dest = parts / f"{i:04d}"
        if dest.exists() and dest.stat().st_size == end - start + 1:
            return
        for attempt in range(6):
            try:
                # Distinct query avoids intermediaries caching a different byte range.
                req = urllib.request.Request(URL + f"?chunk={i}", headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    expected = f"bytes {start}-{end}/{SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError(f"Invalid range response: {response.status}, {response.headers.get('Content-Range')}")
                    tmp = dest.with_suffix(".partial")
                    with tmp.open("wb") as f:
                        while data := response.read(1024 * 1024):
                            f.write(data)
                if tmp.stat().st_size != end - start + 1:
                    raise RuntimeError("Truncated download")
                tmp.replace(dest)
                return
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 20))

    if not archive.exists() or archive.stat().st_size != SIZE:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, _ in enumerate(pool.map(fetch, range(count)), 1):
                if n % 10 == 0 or n == count:
                    print(f"Downloaded {n}/{count} chunks", flush=True)
        tmp = archive.with_suffix(".assembling")
        with tmp.open("wb") as out:
            for i in range(count):
                with (parts / f"{i:04d}").open("rb") as src:
                    while data := src.read(8 * 1024 * 1024):
                        out.write(data)
        tmp.replace(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        while data := f.read(8 * 1024 * 1024):
            digest.update(data)
    if digest.hexdigest() != SHA256:
        raise RuntimeError("Archive SHA256 mismatch; remove the archive and retry")
    print("Archive SHA256 verified", flush=True)
    target = raw / "pusht_expert_train.h5"
    marker = target.with_suffix(".h5.complete")
    if not (target.exists() and marker.exists() and marker.read_text().strip() == SHA256):
        partial = target.with_suffix(".h5.partial")
        subprocess.run(["zstd", "-d", "-f", str(archive), "-o", str(partial)], check=True)
        partial.replace(target)
        marker.write_text(SHA256 + "\n")
    for part in parts.iterdir():
        part.unlink()
    print(f"Ready: {target}", flush=True)


if __name__ == "__main__":
    main()
