"""Reproduce the submitted CSV from the package alone and compare it byte for byte.
Runs code/analysis/make_submission.py (package copy, deadline code) on package checkpoints; the holdout npz files are
linked into code/data/work/holdout for the test only (normally load_holdout downloads them from Hugging Face).
Usage: python verification/check_package.py
"""
import filecmp
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "verification", "pkg_57267734")
SENT = ["ph1", "ph1_10p_s0", "ph1_10p_s1", "ph_base_s0", "ph_base_s1"] + [f"ph_fill_s{s}" for s in range(10, 19)] + \
       ["curr_ph_dur_emb_s21"]
ISO = ["expert0", "expert1", "expert3"]


def main():
    hd = os.path.join(PKG, "code/data/work/holdout")
    os.makedirs(hd, exist_ok=True)
    for f in ("subj00_holdout01_sentence.npz", "subj00_holdout2_word.npz"):
        dst = os.path.join(hd, f)
        if not os.path.exists(dst):
            os.symlink(os.path.realpath(os.path.join(ROOT, "data/work/holdout", f)), dst)
    out = os.path.join(ROOT, "verification", "repro_57267734.csv")
    ck = lambda g, n: os.path.join(PKG, "checkpoints", g, f"{n}.pt")
    cmd = [sys.executable, os.path.join(PKG, "code/analysis/make_submission.py"), "--out", out,
           "--tau-sent", "1", "--tau-word", "1", "--shift-sent", "0.06",
           "--extra-scores", os.path.join(PKG, "checkpoints/dascoli/holdout_dascoli_scores.npz"),
           "--extra-w-sent", "0.75", "--extra-w-word", "0", "--extra-min-avail", "1.5",
           "--word-ckpts", ",".join(ck("isolated", n) for n in ISO)] + [ck("sentence", n) for n in SENT]
    try:
        r = subprocess.run(cmd, cwd=PKG, capture_output=True, text=True)
        print(r.stdout[-600:], r.stderr[-1500:] if r.returncode else "")
        same = r.returncode == 0 and filecmp.cmp(out, os.path.join(PKG, "submission.csv"), shallow=False)
        print("REPRODUCED BYTE-IDENTICAL" if same else "MISMATCH or FAILED")
    finally:                                              # keep the package clean: remove the test links
        for f in os.listdir(hd):
            os.remove(os.path.join(hd, f))
        os.removedirs(hd)


if __name__ == "__main__":
    main()
