"""sub-29: is the timemeg order scrambled relative to text order? Compare onsets with sub-0 per word in FILE
order (events row order = text order), using the 3421 words shared with sub-0 (sub-0 has 6 extra at the end)."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import norm_word      # noqa: E402

EV = os.path.join(ROOT, "data", "work", "events")


def words_file_order(p):
    ev = pd.read_csv(p, sep="\t")
    w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"])
    w = w.assign(norm=w.segment.map(norm_word))
    return w[w.norm != ""].reset_index(drop=True)


def main():
  for ses in ("11", "12"):
      r = words_file_order(os.path.join(EV, f"sub-0_ses-{ses}_task-Sherlock1_run-2_events.tsv"))
      for sub in (1, 23, 29, 31):
          w = words_file_order(os.path.join(EV, f"sub-{sub}_ses-{ses}_task-Sherlock1_run-1_events.tsv"))
          n = min(len(w), len(r))
          same = (w.norm.values[:n] == r.norm.values[:n]).mean()
          d = w.timemeg.values[:n] - r.timemeg.values[:n]
          mono = (np.diff(w.timemeg.values) >= 0).mean()
          dd = np.abs(np.diff(d))
          print(f"ses-{ses} sub-{sub:2d}: words {len(w)} vs sub-0 {len(r)}; same word in file order {same:.4f}; "
                f"timemeg monotonic in file order {mono:.4f}; dt range {d.min():.2f}..{d.max():.2f} s; "
                f"word-to-word dt jumps > 0.5 s: {(dd > 0.5).sum()} (max {dd.max():.2f} s)")
      w = words_file_order(os.path.join(EV, f"sub-29_ses-{ses}_task-Sherlock1_run-1_events.tsv"))
      d = w.timemeg.values[:len(w)] - r.timemeg.values[:len(w)]
      j = np.nonzero(np.abs(np.diff(d)) > 0.5)[0][:6]
      for i in j:
          print(f"    jump after word {i} '{w.norm[i]}' sentence {w.sentenceidx[i]} -> {w.sentenceidx[i+1]}: dt {d[i]:.2f} -> {d[i+1]:.2f}")

  for ses in ("11", "12"):
    for sub in (1, 29):
      w = words_file_order(os.path.join(EV, f"sub-{sub}_ses-{ses}_task-Sherlock1_run-1_events.tsv"))
      t = w.sort_values("timemeg", kind="stable")
      blocks = int((t.sentenceidx.values[1:] != t.sentenceidx.values[:-1]).sum()) + 1
      order = t.groupby("sentenceidx", sort=False).head(1).sentenceidx.values
      print(f"ses-{ses} sub-{sub}: time-sorted words form {blocks} sentence blocks for {w.sentenceidx.nunique()} "
            f"sentences; sentences presented out of text order: {int((np.diff(order) < 0).sum())}")


if __name__ == "__main__":
    main()
