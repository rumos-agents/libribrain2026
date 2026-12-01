"""Build the verification package for Kaggle submission 57267734
(sub_ph14s21_dasc075_avail1.5_shift0.06_t1_isoens.csv, Deep track, 2026-10-16 11:39 UTC).

Layout (OUT = verification/pkg_57267734):
  code/lb/                      library as of the deadline (train.py, data.py restored from Claude file history:
                                the only later edits were a post-competition study; others unchanged since <= 10-16)
  code/analysis/                make_submission.py (CSV builder), iso_expert.py (isolated-word expert training)
  code/dascoli_ref/             d'Ascoli et al. reference reproduction (run.py, patches, src, README)
  code/data/index/index.json    train word counts (prior correction) + vocab
  checkpoints/sentence/*.pt     15 sentence models;  checkpoints/isolated/*.pt  3 isolated-word experts
  checkpoints/dascoli/          best_state_dict.pt + holdout_dascoli_scores.npz (its holdout scores, fused at w .75)
  configs/*.json                training config stored in each checkpoint
  submission.csv                the submitted file;  MANIFEST.sha256
Usage: python verification/build_package.py   (then verification/check_package.py)
"""
import hashlib
import json
import os
import shutil

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "verification", "pkg_57267734")
HIST = "/home/rumo/.claude/file-history/5a295dee-a253-4877-81ce-2393e61b71ef"
DEADLINE_CODE = {"lb/train.py": "dd614659a0ab0cc9@v28", "lb/data.py": "feb4b52aa2cbf86d@v13"}
SENT = {  # name in package: source checkpoint
    "ph1": "kaggle_runs/full3-k4/ph1/best.pt", "ph1_10p_s0": "kaggle_runs/final-a/ph1_10p/best.pt",
    "ph1_10p_s1": "kaggle_runs/final-b/ph1_10p_seed1/best.pt",
    "ph_base_s0": "server_runs/ph2x/ph_base_s0/best.pt", "ph_base_s1": "server_runs/ph2x/ph_base_s1/best.pt",
    **{f"ph_fill_s{s}": f"server_runs/fill/ph_fill_s{s}/best.pt" for s in range(10, 19)},
    "curr_ph_dur_emb_s21": "server_runs/curr2b/curr_ph_dur_emb_s21/best.pt",
}
ISO = {"expert0": "analysis/cache/iso_expert/expert.pt", "expert1": "analysis/cache/iso_expert1/expert.pt",
       "expert3": "analysis/cache/iso_expert3/expert.pt"}
SUBMITTED = "submissions/sub_ph14s21_dasc075_avail1.5_shift0.06_t1_isoens.csv"


def cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for f in sorted(os.listdir(os.path.join(ROOT, "lb"))):
        if f.endswith(".py"):
            rel = f"lb/{f}"
            src = os.path.join(HIST, DEADLINE_CODE[rel]) if rel in DEADLINE_CODE else os.path.join(ROOT, rel)
            cp(src, os.path.join(OUT, "code", rel))
    for f in ("make_submission.py", "iso_expert.py"):
        cp(os.path.join(ROOT, "analysis", f), os.path.join(OUT, "code", "analysis", f))
    cp(os.path.join(ROOT, "data/index/index.json"), os.path.join(OUT, "code/data/index/index.json"))
    dr = os.path.join(ROOT, "kaggle/dascoli_ref")
    for f in ("run.py", "README.md", "launch_real.sh", "kernel-metadata.json"):
        cp(os.path.join(dr, f), os.path.join(OUT, "code/dascoli_ref", f))
    shutil.copytree(os.path.join(dr, "patches"), os.path.join(OUT, "code/dascoli_ref/patches"))
    shutil.copytree(os.path.join(dr, "src"), os.path.join(OUT, "code/dascoli_ref/src"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    for group, items in (("sentence", SENT), ("isolated", ISO)):
        for name, src in items.items():
            dst = os.path.join(OUT, "checkpoints", group, f"{name}.pt")
            cp(os.path.join(ROOT, src), dst)
            cfg = torch.load(dst, map_location="cpu", weights_only=False).get("cfg", {})
            os.makedirs(os.path.join(OUT, "configs"), exist_ok=True)
            json.dump(dict(source=src, cfg=cfg), open(os.path.join(OUT, "configs", f"{name}.json"), "w"), indent=1, default=str)
    for f in ("best_state_dict.pt", "holdout_dascoli_scores.npz", "ref_summary.json"):
        cp(os.path.join(ROOT, "server_runs/dascoli_all", f), os.path.join(OUT, "checkpoints/dascoli", f))
    cp(os.path.join(ROOT, SUBMITTED), os.path.join(OUT, "submission.csv"))
    lines = []
    for dp, _, fs in sorted(os.walk(OUT)):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            if f != "MANIFEST.sha256":
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                lines.append(f"{h}  {os.path.relpath(p, OUT)}")
    open(os.path.join(OUT, "MANIFEST.sha256"), "w").write("\n".join(lines) + "\n")
    print(f"package {OUT}: {len(lines)} files")


if __name__ == "__main__":
    main()
