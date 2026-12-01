"""Where do sub-29/31/32 event word sequences differ from sub-0's (Sherlock1 ses-11/12)?"""
import difflib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests_broad.inspect_broad import words      # noqa: E402

EV = os.path.join(ROOT, "data", "work", "events")
for ses in ("11", "12"):
    r = words(os.path.join(EV, f"sub-0_ses-{ses}_task-Sherlock1_run-2_events.tsv"))
    for sub in (29, 31, 32):
        w = words(os.path.join(EV, f"sub-{sub}_ses-{ses}_task-Sherlock1_run-1_events.tsv"))
        sm = difflib.SequenceMatcher(a=list(r.norm), b=list(w.norm), autojunk=False)
        ops = [(t, i1, i2, j1, j2, " ".join(r.norm.values[i1:i2])) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
        print(f"ses-{ses} sub-{sub}: {ops}")
