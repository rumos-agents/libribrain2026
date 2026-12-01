"""Download all 64 broad event TSVs and a few broad h5 sessions (kept as h5 for inspection) into data/work,
convert them to scaled fp16 memmaps with the pipeline's own prepare_sessions."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb import broad                                    # noqa: E402
from lb.common import session_id                        # noqa: E402
from lb.data import fetch_events, prepare_sessions     # noqa: E402

W = os.path.join(ROOT, "data", "work")
H5_SESSIONS = [("1", "11"), ("13", "12"), ("23", "11"), ("23", "12")]


def main():
    fetch_events(broad.broad_sessions(broad.ALL_SUBJECTS), os.path.join(W, "events"))
    n_ev = len([f for f in os.listdir(os.path.join(W, "events")) if not f.startswith("sub-0_")])
    print(f"broad event files: {n_ev}")
    sess = [dict(sid=session_id("Sherlock1", ses, "1", sub), task="Sherlock1", ses=ses, run="1", subject=sub)
            for sub, ses in H5_SESSIONS]
    done = prepare_sessions(sess, os.path.join(W, "h5"), os.path.join(W, "mm"), threads=2, keep_h5=True)
    print(json.dumps(done))


if __name__ == "__main__":
    main()
