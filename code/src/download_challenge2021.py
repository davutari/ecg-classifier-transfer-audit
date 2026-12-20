"""Download the external sources of the PhysioNet/CinC Challenge 2021 (PTB and PTB-XL subsets excluded).

Usage: python download_challenge2021.py [target_dir] [--workers 4]
Resumable: existing non-empty files are skipped; the file list is cached in <target>/_file_list.txt.
Keep --workers low (<= 6): PhysioNet temporarily blocks clients that open many parallel connections.
"""
import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://physionet.org/files/challenge-2021/1.0.3/"
SOURCES = ["georgia", "chapman_shaoxing", "ningbo", "cpsc_2018", "cpsc_2018_extra", "st_petersburg_incart"]

session = requests.Session()
session.headers.update({"User-Agent": "research-download"})
session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=64))


def listing(sub):
    r = session.get(BASE + sub, timeout=60)
    r.raise_for_status()
    return re.findall(r'href="([^"?/][^"]*)"', r.text)


def download(rel, target):
    path = target / rel
    if path.exists() and path.stat().st_size > 0:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for _ in range(5):
        try:
            r = session.get(BASE + rel, timeout=120)
            r.raise_for_status()
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return len(r.content)
        except Exception as e:  # noqa: BLE001
            error = e
    print(f"ERROR {rel}: {error}", file=sys.stderr)
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", default=str(Path(__file__).resolve().parents[2] / "data" / "raw" / "challenge2021"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    target = Path(a.target)

    cache = target / "_file_list.txt"
    if cache.exists():
        files = cache.read_text().split()
    else:
        files = []
        for s in SOURCES:
            for g in [x for x in listing(f"training/{s}/") if x.endswith("/")]:
                for f in listing(f"training/{s}/{g}"):
                    if f.endswith((".hea", ".mat")):
                        files.append(f"training/{s}/{g}{f}")
            print(f"{s}: {len(files)} files listed so far", flush=True)
        target.mkdir(parents=True, exist_ok=True)
        cache.write_text("\n".join(files))
    for p in target.rglob("*.part"):  # remove incomplete downloads
        p.unlink()
    print(f"{len(files)} files in list", flush=True)

    total, errors = 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(download, f, target) for f in files]
        for i, f in enumerate(as_completed(jobs), 1):
            n = f.result()
            if n < 0:
                errors += 1
            else:
                total += n
            if i % 5000 == 0:
                print(f"{i}/{len(files)} files, {total / 1e9:.2f} GB, errors {errors}", flush=True)
    print(f"DONE: {len(files)} files, {total / 1e9:.2f} GB new, errors {errors}")


if __name__ == "__main__":
    main()
