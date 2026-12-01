"""Analyse the existing zero_meg control run (kaggle_runs/ctrl_timing/{A1_meg,A1_zero_meg}): a
matched pair (identical cfg: arch A1, alpha=4, beta=1, 3000 steps, same sessions/sessions_file,
seed) differing only in cfg.zero_meg. zero_meg=True replaces MEG with zeros in train() and predict()
(lb/train.py: `if zero_meg: b["x"] = torch.zeros_like(b["x"])`) while keeping real query onset times,
crop lengths and query counts -- i.e. it measures how much of the "sentence mode" validation score
is attributable to onset-timing/crop-structure alone, with zero brain signal.

This reads only the already-produced metrics.jsonl files (no GPU, no retraining). It:
  1. Prints the matched meg vs zero_meg trajectory (val_sentence and val_word, tau0 fixed per audit 01).
  2. Computes what fraction of the real-MEG lift over chance (0.20) is reproduced by zero_meg alone,
     at the common step 3000 (same step for both arms -> a fair, matched comparison; "best own step"
     is also shown for reference but is not the headline number since best-step selection differs
     between arms and would bias the comparison).
  3. Sanity-checks that this is a real finding and not a broken bacc_at_k: val_word for the REAL-MEG
     arm is NOT pegged at chance and rises with training, so the harness can detect signal when
     present; val_word for zero_meg is checked for being *exactly* 0.2 (consistent with every
     isolated-word example collapsing to an identical input: x=0, single query at q=0, fixed 1s
     window -> a constant classifier, whose balanced top-10 accuracy over 50 classes is exactly
     10/50=0.20 by construction, not evidence of signal).
"""
import json
import os

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
CHANCE = 0.20


def load(run):
    return [json.loads(l) for l in open(os.path.join(ROOT, "kaggle_runs/ctrl_timing", run, "metrics.jsonl"))]


def main():
    meg = {r["step"]: r for r in load("A1_meg")}
    zero = {r["step"]: r for r in load("A1_zero_meg")}
    steps = sorted(set(meg) & set(zero))
    print("step | val_sentence/tau0  meg    zero   | val_word/tau0   meg    zero")
    for s in steps:
        vm, vz = meg[s]["val_sentence/tau0.0/bacc10"], zero[s]["val_sentence/tau0.0/bacc10"]
        wm, wz = meg[s]["val_word/tau0.0/bacc10"], zero[s]["val_word/tau0.0/bacc10"]
        print(f"{s:5d} |                    {vm:.4f} {vz:.4f}   |                 {wm:.4f} {wz:.4f}")

    last = steps[-1]
    vm, vz = meg[last]["val_sentence/tau0.0/bacc10"], zero[last]["val_sentence/tau0.0/bacc10"]
    frac = (vz - CHANCE) / (vm - CHANCE)
    print(f"\nAt matched step {last} (same training budget for both arms, identical cfg otherwise):")
    print(f"  val_sentence bacc10: real-MEG={vm:.4f}, zero_meg={vz:.4f}, chance={CHANCE:.4f}")
    print(f"  zero_meg captures {frac:.1%} of (real_MEG - chance) using ONLY onset timing / crop "
          f"length / query count -- no MEG signal at all.")

    # sanity: harness is not degenerate -- real MEG word-mode score moves and exceeds chance
    wm_series = [meg[s]["val_word/tau0.0/bacc10"] for s in steps]
    wz_series = [zero[s]["val_word/tau0.0/bacc10"] for s in steps]
    print(f"\nSanity: val_word/tau0 (real MEG) across steps: {[round(x,4) for x in wm_series]} "
          f"(rises above chance -> harness detects signal when present)")
    print(f"        val_word/tau0 (zero_meg) across steps:   {[round(x,4) for x in wz_series]} "
          f"(expect exactly {CHANCE} every time: isolated-word crops with x=0 are a CONSTANT input "
          f"(fixed q=0, fixed 1s window) -> a degenerate constant classifier scores exactly 10/50 "
          f"balanced-top10, not a sign of leakage)")
    assert all(abs(w - CHANCE) < 1e-9 for w in wz_series), "unexpected: zero_meg word-mode is not pegged at chance"
    assert all(w > CHANCE + 0.005 for w in wm_series[1:]), "unexpected: real-MEG word-mode never exceeds chance"
    print("\nBoth sanity assertions hold.")


if __name__ == "__main__":
    main()
