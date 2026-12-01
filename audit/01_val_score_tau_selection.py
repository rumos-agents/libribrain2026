"""Check: does the recorded val_score / best-checkpoint-selection in existing run artifacts match
what the CURRENT lb/train.py formula would compute (a single, pre-fixed select_tau), or does it
look like an earlier version maximised over the logged calibration taus (0.0, 0.5, 1.0) -- i.e.
picked the tau that scores best *on the validation set itself* before reporting the number?

This does not re-run training (forbidden / needs GPU). It re-derives val_score independently from
the raw per-tau numbers stored in each run's metrics.jsonl / best.pt, using the CURRENT formula
(lb/train.py: score = r[f"val_sentence/tau{select_tau}/bacc10"], select_tau = cfg.get("select_tau", 0.0)),
and compares it against what was actually stored as "val_score" / used to pick best.pt at the time.
A mismatch proves max-over-tau selection was used to produce that artifact.
"""
import glob
import json
import os

import torch

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
TAUS = (0.0, 0.5, 1.0)


def current_formula_score(rec, select_tau=0.0):
    return rec.get(f"val_sentence/tau{select_tau}/bacc10")


def analyse_run(run_dir):
    mpath = os.path.join(run_dir, "metrics.jsonl")
    bpath = os.path.join(run_dir, "best.pt")
    if not (os.path.exists(mpath) and os.path.exists(bpath)):
        return None
    recs = [json.loads(l) for l in open(mpath)]
    print(f"\n=== {run_dir} ({len(recs)} eval points) ===")
    mismatches = 0
    for r in recs:
        stored = r.get("val_score")
        taus_here = {t: r.get(f"val_sentence/tau{t}/bacc10") for t in TAUS}
        best_tau_val = max(v for v in taus_here.values() if v is not None)
        fixed0 = taus_here[0.0]
        is_max_over_tau = stored is not None and abs(stored - best_tau_val) < 1e-9
        is_fixed_tau0 = stored is not None and abs(stored - fixed0) < 1e-9
        tag = "MAX-OVER-TAU" if (is_max_over_tau and not is_fixed_tau0) else ("fixed-tau0" if is_fixed_tau0 else "other")
        if is_max_over_tau and not is_fixed_tau0:
            mismatches += 1
        print(f"  step={r.get('step'):>5}  stored val_score={stored:.4f}  tau0={fixed0:.4f}  "
              f"tau0.5={taus_here[0.5]:.4f}  tau1.0={taus_here[1.0]:.4f}  -> {tag}")
    ck = torch.load(bpath, map_location="cpu", weights_only=False)
    m = ck["metrics"]
    stored_best = m.get("val_score")
    fixed0_best = m.get("val_sentence/tau0.0/bacc10")
    print(f"  best.pt: step={ck['step']} stored val_score={stored_best:.4f} vs val_sentence/tau0.0/bacc10={fixed0_best:.4f} "
          f"(diff {stored_best - fixed0_best:+.4f})  cfg select_tau in run_info={m.get('select_tau')}")
    return dict(run=run_dir, n_eval=len(recs), n_mismatch_vs_tau0=mismatches,
                best_step=ck["step"], best_val_score_stored=stored_best, best_val_tau0=fixed0_best)


def main():
    print("Current lb/train.py formula (verified by reading the file):")
    print('  select_tau = float(cfg.get("select_tau", 0.0)); assert select_tau in TAUS')
    print('  score = r.get(f"val_sentence/tau{select_tau}/bacc10", -1)   # single fixed tau, never max()')
    summary = []
    for run_dir in sorted(glob.glob(os.path.join(ROOT, "kaggle_runs/*/*")) + glob.glob(os.path.join(ROOT, "runs/*/*"))):
        if os.path.isdir(run_dir):
            r = analyse_run(run_dir)
            if r:
                summary.append(r)
    print("\n=== SUMMARY: runs whose stored val_score disagrees with the current fixed-tau0 formula ===")
    for r in summary:
        flag = "LEAK (max-over-tau at some/all eval points)" if r["n_mismatch_vs_tau0"] > 0 else "consistent with fixed tau0"
        print(f"  {r['run']:55s} best_step={r['best_step']:<5} stored={r['best_val_score_stored']:.4f} "
              f"tau0={r['best_val_tau0']:.4f} diff={r['best_val_score_stored']-r['best_val_tau0']:+.4f}  -> {flag}")


if __name__ == "__main__":
    main()
