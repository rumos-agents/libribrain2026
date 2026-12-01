"""Summarise one or more run dirs (each with metrics.jsonl): per eval step, the fixed-tau val/train
scores, losses, and the train-val gap. Usage: python analysis/summarize.py <run_dir> [<run_dir> ...]"""
import json
import os
import sys


def fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def main():
    for d in sys.argv[1:]:
        p = os.path.join(d, "metrics.jsonl")
        if not os.path.exists(p):
            print(f"{d}: no metrics.jsonl")
            continue
        rows = [json.loads(l) for l in open(p)]
        t = rows[-1].get("select_tau", 1.0)
        print(f"\n== {d}  (select_tau {t}, alpha {rows[-1].get('alpha')}, beta {rows[-1].get('beta')})")
        print(" step  elapsed  wep   loss    valloss | val_start@10 val_sent@10 val_word@10 val_sent@1 | train_sent@10 | gap   | val_sent@10 tau0/.5/1")
        for r in rows:
            vs = r.get(f"val_sentence/tau{t}/bacc10", float("nan"))
            vss = r.get(f"val_sentstart/tau{t}/bacc10", float("nan"))
            vw = r.get(f"val_word/tau{t}/bacc10", float("nan"))
            v1 = r.get(f"val_sentence/tau{t}/bacc1", float("nan"))
            ts = r.get(f"trainsub_sentence/tau{t}/bacc10", float("nan"))
            taus = "/".join(fmt(r.get(f"val_sentence/tau{x}/bacc10", float('nan'))) for x in (0.0, 0.5, 1.0))
            print(f" {r['step']:5d} {r.get('elapsed', 0):7.0f}  {r.get('word_epochs', float('nan')):4.1f}  {r.get('loss', float('nan')):.3f}  {r.get('val_loss', float('nan')):.3f}  |"
                  f"    {vss:.3f}       {vs:.3f}       {vw:.3f}      {v1:.3f}   |    {ts:.3f}     | {ts - vs:+.3f} | {taus}")
        last = rows[-1]
        corp = sorted({k.split('/')[2] for k in last if k.startswith(f"val_sentence/tau{t}/") and k.count('/') == 3})
        if corp:
            print("  per corpus (val_sentence, last): " + ", ".join(f"{c} {last[f'val_sentence/tau{t}/{c}/bacc10']:.3f}" for c in corp))


if __name__ == "__main__":
    main()
