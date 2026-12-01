"""Submission CSV from external (d'Ascoli) holdout scores alone: softmax of row-z-scored cosine scores on all rows.
Usage: python analysis/dascoli_submission.py <holdout_dascoli_scores.npz> <out.csv>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lb.train import write_submission  # noqa: E402

D = np.load(sys.argv[1])["scores"].astype(np.float64)
assert D.shape == (960, 50)
Z = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
P = np.exp(Z - Z.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
write_submission(sys.argv[2], P)
print(f"wrote {sys.argv[2]}: distinct top-1 sentence {len(np.unique(P[:868].argmax(1)))}, isolated {len(np.unique(P[868:].argmax(1)))}")
