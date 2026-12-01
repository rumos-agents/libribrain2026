"""One-off: download a single MOCHATIMIT h5 (sub-0 ses-1) for the zone-leak-magnitude and
time-base checks. ~409 MB, within the <500MB single-file / ~2GB total download budget."""
import os
import sys

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.common import REPO_OF_TASK, h5_relpath
from lb.data import _get

task, ses, run = "MOCHATIMIT", "1", "1"
rel = h5_relpath(task, ses, run)
dst = os.path.join(ROOT, "audit/dl", os.path.basename(rel))
if os.path.exists(dst):
    print("already have", dst, os.path.getsize(dst))
else:
    url = f"https://huggingface.co/datasets/{REPO_OF_TASK[task]}/resolve/main/{rel}"
    print("downloading", url)
    _get(url, dst)
    print("done", dst, os.path.getsize(dst))
