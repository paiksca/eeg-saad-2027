"""Fetch test inputs into a new, empty directory. Read only on the Codabench side (it never submits or posts).
Usage:
  fetch_test.py codabench <out dir> [--phase 29839]   phase input data via a logged-in web session, then a safe unzip
  fetch_test.py box <zip name> <out dir> [--raw] [--max N] [--jobs 2]   CND members of a zip on the NJU box share
Codabench credentials come from CODABENCH_USERNAME and CODABENCH_PASSWORD in the environment and are never printed."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import webcb  # noqa: E402


def safe_unzip(path, dst):
    """Extract a zip, refusing absolute paths and parent-directory members."""
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            p = os.path.normpath(i.filename)
            if p.startswith(("/", "..")) or os.path.isabs(p):
                raise SystemExit(f"unsafe member {i.filename!r}")
        z.extractall(dst)
        return [(i.filename, i.file_size) for i in z.infolist()]


def from_codabench(out, phase):
    w = webcb.login()
    ph = webcb.phase(w, phase)
    sets = [d for t in ph["tasks"] for d in t["public_datasets"] if d["type"] == "input_data"]
    if not sets:
        raise SystemExit(f"phase {phase} lists no input data")
    for d in sets:
        fn = os.path.join(out, re.sub(r"[^\w.-]", "_", d["file_name"] or d["key"] + ".zip"))
        hs, n = hashlib.sha256(), 0
        with w.get(webcb.B + f"/datasets/download/{d['key']}/", timeout=3600, stream=True) as r:
            r.raise_for_status()
            with open(fn + ".part", "wb") as f:
                for b in r.iter_content(1 << 22):
                    f.write(b)
                    hs.update(b)
                    n += len(b)
        os.replace(fn + ".part", fn)
        print(json.dumps({"name": d["name"], "description": d["description"], "file": fn, "bytes": n, "sha256": hs.hexdigest()}))
        if zipfile.is_zipfile(fn):
            for name, size in safe_unzip(fn, os.path.join(out, "extracted")):
                print(f"  {size:>12}  {name}")


def from_box(zipname, out, raw, maxs, jobs):
    import rangefetch
    names = list(rangefetch.index(zipname))
    pat = r"(pre_dataSub|pre_dataStim|dataSub)(\d+)\.mat" if raw else r"(pre_dataSub|pre_dataStim)(\d+)\.mat"
    mem = [(x, m) for x in names for m in [re.fullmatch(pat, os.path.basename(x))] if m]
    subs = sorted({int(m.group(2)) for _, m in mem})[:maxs]
    todo = [x for x, m in mem if int(m.group(2)) in subs]
    t0 = time.time()

    def get(x):
        dst = os.path.join(out, x)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            rangefetch.fetch(zipname, x, dst)
        return x, os.path.getsize(dst)

    total = 0
    with ThreadPoolExecutor(jobs) as ex:
        for x, n in ex.map(get, todo):
            total += n
            print(f"{time.time() - t0:7.1f} s  {n / 1e6:8.1f} MB  {x}", flush=True)
    print(f"fetched {len(todo)} files, {total / 1e9:.2f} GB, {time.time() - t0:.0f} s, subjects {subs}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["codabench", "box"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--phase", type=int, default=29839)
    ap.add_argument("--raw", action="store_true", help="also fetch the raw 128 Hz dataSub files (needed for the output length)")
    ap.add_argument("--max", type=int, default=999)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    out = a.args[-1]
    os.makedirs(out, exist_ok=True)
    if a.source == "codabench":
        from_codabench(out, a.phase)
    else:
        from_box(a.args[0], out, a.raw, a.max, a.jobs)
