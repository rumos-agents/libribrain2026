"""Kaggle environment probe (CPU, no GPU quota): disk, RAM, CPUs, HF download speed, h5 -> fp16 speed.

Writes /kaggle/working/probe.json and prints everything.
"""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import time
import urllib.request

OUT = "/kaggle/working/probe.json"
SCRATCH = "/kaggle/tmp_probe"
REPO = "pnpl/LibriBrain"
res = {}


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def save():
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def disk(path):
    try:
        u = shutil.disk_usage(path)
        return {"total_gb": round(u.total / 1e9, 1), "free_gb": round(u.free / 1e9, 1)}
    except Exception as e:  # noqa: BLE001
        return str(e)


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    res["df"] = sh("df -h")
    res["disk"] = {p: disk(p) for p in ["/", "/kaggle/working", SCRATCH, "/tmp", "/dev/shm"]}
    res["free"] = sh("free -g")
    res["nproc"] = os.cpu_count()
    res["mounts_kaggle"] = sh("ls -la /kaggle")
    save()
    print(json.dumps(res, indent=1), flush=True)

    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/Sherlock1/derivatives/serialised"
    files = [f["path"] for f in json.load(urllib.request.urlopen(url, timeout=60)) if f["path"].endswith(".h5")]
    files = sorted(files)[:5]

    def fetch(p):
        dst = os.path.join(SCRATCH, os.path.basename(p))
        t = time.time()
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{REPO}/resolve/main/{p}", dst)
        return dst, os.path.getsize(dst), time.time() - t

    t0 = time.time()
    dst, size, dt = fetch(files[0])
    res["single_download"] = {"file": files[0], "MB": round(size / 1e6), "s": round(dt, 1), "MB_per_s": round(size / 1e6 / dt, 1)}
    save()
    print(res["single_download"], flush=True)

    t = time.time()
    with cf.ThreadPoolExecutor(4) as ex:
        out = list(ex.map(fetch, files[1:5]))
    tot = sum(o[1] for o in out)
    res["parallel4_download"] = {"MB": round(tot / 1e6), "s": round(time.time() - t, 1), "MB_per_s": round(tot / 1e6 / (time.time() - t), 1)}
    save()
    print(res["parallel4_download"], flush=True)

    import h5py
    import numpy as np
    t = time.time()
    with h5py.File(dst) as f:
        d = f["data"]
        mm = np.lib.format.open_memmap(os.path.join(SCRATCH, "x.npy"), mode="w+", dtype=np.float16, shape=d.shape)
        step = 50000
        for s in range(0, d.shape[1], step):
            blk = d[:, s:s + step]
            sc = np.median(np.abs(blk - np.median(blk, 1, keepdims=True)), 1, keepdims=True) + 1e-30
            mm[:, s:s + step] = (blk / sc).astype(np.float16)
        mm.flush()
    res["h5_to_fp16"] = {"samples": int(d.shape[1]), "s": round(time.time() - t, 1)}
    res["total_s"] = round(time.time() - t0, 1)
    save()
    print(res["h5_to_fp16"], flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
        save()
        print("PROBE_ERROR", repr(e), flush=True)
        raise
