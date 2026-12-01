"""Parse EVAL lines from a kernel log (live log or fetched log.txt) into per-run tables.
Each EVAL line is one dict (metrics first, then step=..., val_score=...); parsed per line, so values can
never be attributed to the wrong step. Usage: python analysis/live_evals.py <logfile> [...]"""
import re
import sys

COLS = [("step", "step"), ("val_score", "sel(t1)"), ("val_sentstart/tau0.5/bacc10", "sent t.5"),
        ("val_word/tau0.0/bacc10", "iso t0"), ("val_word/tau0.5/bacc10", "iso t.5"),
        ("trainsub_sentstart/tau0.5/bacc10", "trn t.5"), ("val_loss", "vloss")]


def main():
    for path in sys.argv[1:]:
        print(f"\n== {path}")
        run = None
        for line in open(path, errors="replace"):
            m = re.search(r"=== RUN (\S+):", line)
            if m:
                run = m.group(1)
                print(f" -- {run}\n   " + " ".join(f"{h:>8s}" for _, h in COLS))
                continue
            if "EVAL " not in line:
                continue
            kv = dict(re.findall(r"(\S+)=(-?[\d.]+|nan)", line.split("EVAL ", 1)[1]))
            print("   " + " ".join(f"{kv.get(k, '-'):>8.8s}" for k, _ in COLS))


if __name__ == "__main__":
    main()
