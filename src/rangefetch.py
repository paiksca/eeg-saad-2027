"""Fetch one stored (uncompressed) zip member from the NJU box share by byte range, with curl retries and resume.
Usage: rangefetch.py <zipname> <member> <dst>. Member offsets are cached in data/index_<zip>.json."""
import json, os, struct, subprocess, sys, zipfile
from remotezip import RemoteZip
URL = "https://box.nju.edu.cn/d/46b45dbcf6b5408482ca/files/?p=/{}&dl=1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def index(zipname):
    p = os.path.join(ROOT, "data", f"index_{zipname}.json")
    if os.path.exists(p):
        return json.load(open(p))
    import time
    for attempt in range(40):
        try:
            with RemoteZip(URL.format(zipname)) as z:
                idx = {i.filename: [i.header_offset, i.compress_size, i.compress_type, i.file_size] for i in z.infolist()}
            break
        except Exception as e:
            print("index retry", attempt, str(e)[:80], flush=True)
            time.sleep(10)
    json.dump(idx, open(p, "w"))
    return idx


def curl_range(zipname, a, b, dst):
    for attempt in range(30):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if have >= b - a + 1:
            return
        r = subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-all-errors", "--max-time", "900",
                            "-r", f"{a + have}-{b}", "-o", "-", URL.format(zipname)], capture_output=True)
        if r.returncode == 0 or r.stdout:
            with open(dst, "ab") as f:
                f.write(r.stdout)
    raise RuntimeError(f"range fetch failed {zipname} {a}-{b}")


def fetch(zipname, member, dst):
    off, csize, ctype, fsize = index(zipname)[member]
    hdr = dst + ".hdr"
    if os.path.exists(hdr): os.remove(hdr)
    curl_range(zipname, off, off + 29, hdr)
    h = open(hdr, "rb").read(); os.remove(hdr)
    assert h[:4] == b"PK\x03\x04", "bad local header"
    nlen, xlen = struct.unpack("<HH", h[26:30])
    start = off + 30 + nlen + xlen
    part = dst + ".part"
    curl_range(zipname, start, start + csize - 1, part)
    if ctype == zipfile.ZIP_STORED:
        assert os.path.getsize(part) == fsize
        os.rename(part, dst)
    else:
        import zlib
        data = zlib.decompress(open(part, "rb").read(), -15)
        open(dst, "wb").write(data); os.remove(part)


if __name__ == "__main__":
    fetch(*sys.argv[1:4])
