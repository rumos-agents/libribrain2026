"""Final selection for the UPPER TAIL of the best-of-K private score (not the mean): greedy additions to the already-
submitted set, maximising the 75th / 90th percentile of max_i score_i and P(max > main + .04), under VAL / MIX / PUB.
Model as select10.py: sigma .031, rho = .98 - 1.20 d (d on holdout sentence rows); expert isolated rows +.010 in mu.
Usage: python analysis/select_tail.py"""
import csv
import numpy as np

F = {  # name: (file, mu_val, mu_pub, iso)   mu relative to the 0.667 file (old isolated rows); iso = expert rows
    "main+iso": ("sub_base3ph3_dasc075_avail1.5_shift0.06_t1_isoexpert", 0.0, 0.0, 1),
    "16+iso": ("sub_old6ph10new_dasc075_avail1.5_shift0.06_t1_isoexpert", 0.011, -0.050, 1),
    "LMwide+iso": ("sub_v2_lm0.5_debias_wide_isoexpert", -0.130, 0.021, 1),
    "LMnarrow+iso": ("sub_v2_lm0.5_debias_isoexpert", -0.120, 0.009, 1),
    "timing+iso": ("sub_plain_zero_meg_seed0_t075_t05_isoexpert", -0.200, -0.024, 1),
    "LM1.0+iso": ("sub_v2_lm1.0_debias_isoexpert", -0.250, -0.032, 1),
    "0.667 orig": ("sub_base3ph3_dasc075_avail1.5_shift0.06_t1", 0.0, 0.0, 0),
    "0.688 orig": ("sub_v2_lm0.5_debias_wide", -0.130, 0.021, 0),
    "B LM16+iso": ("sub_old6ph10new_lm0.5_debias_wide_isoexpert", -0.119, 0.021 - 0.0, 1),
    "curr single+iso": ("sub_curr_single_dasc075_avail1.5_shift0.06_t1_isoexpert", -0.026, None, 1),
    "ph14+iso": ("sub_ph14_dasc075_avail1.5_shift0.06_t1_isoexpert", 0.011, None, 1),
    "LM.1 orig": ("sub_v2_lm0.1_debias", -0.016, -0.015, 0),
    "dasc no avail": ("sub_base3ph3_dasc075_shift0.06_t1", -0.005, -0.013, 0),
    "ph14curr+iso": ("sub_ph14curr_dasc075_avail1.5_shift0.06_t1_isoexpert", 0.0095, None, 1),
}
SUBMITTED = ["main+iso", "16+iso", "LMwide+iso", "LMnarrow+iso", "timing+iso", "LM1.0+iso"]
SELECTABLE_OLD = ["0.667 orig", "0.688 orig", "LM.1 orig", "dasc no avail"]   # submitted earlier, selectable for free
NEW = ["B LM16+iso", "curr single+iso", "ph14+iso", "ph14curr+iso"]


def T(p):
    return np.argsort(-np.array([[float(x) for x in r[1:51]] for r in list(csv.reader(open(f"submissions/{p}.csv")))[1:869]]), 1)[:, :10]


names = list(F)
Tt = {n: T(F[n][0]) for n in names}
N = len(names)
D = np.zeros((N, N))
for i in range(N):
    for j in range(i + 1, N):
        D[i, j] = D[j, i] = 1 - np.mean([len(set(a) & set(b)) for a, b in zip(Tt[names[i]], Tt[names[j]])]) / 10
R = np.clip(0.98 - 1.20 * D, 0.05, 1.0)
for i in range(N):                       # isolated rows (14% of private) differ between expert and old versions
    for j in range(N):
        if i != j and F[names[i]][3] != F[names[j]][3]:
            R[i, j] *= 0.90
np.fill_diagonal(R, 1.0)
w, V = np.linalg.eigh(R)
R = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
rng = np.random.default_rng(0)
E = rng.multivariate_normal(np.zeros(N), float(__import__("os").environ.get("SIGMA", "0.053")) ** 2 * R, size=40000)


def mu(scn):
    out = []
    for n in names:
        _, v, p, iso = F[n]
        x = v if scn == "VAL" or p is None else (p if scn == "PUB" else 0.5 * (v + p))
        out.append(x + 0.010 * iso)
    return np.array(out)


def stats(sel, scn):
    m = mu(scn)
    X = (m[sel][None] + E[:, sel]).max(1)
    base = m[names.index("main+iso")]
    return np.percentile(X, 75) - base, np.percentile(X, 90) - base, np.mean(X > base + 0.04), X.mean() - base


for scn in ("VAL", "MIX", "PUB"):
    sel = [names.index(n) for n in SUBMITTED + ["0.667 orig", "0.688 orig"]]
    q75, q90, p, mn = stats(sel, scn)
    print(f"\n{scn}: 8 = 6 submitted today + 0.667/0.688 originals: mean {mn:+.4f}  p75 {q75:+.4f}  p90 {q90:+.4f}  P(> main+.04) {p:.2f}")
    pool = [names.index(n) for n in NEW + [x for x in SELECTABLE_OLD if x not in ("0.667 orig", "0.688 orig")]]
    while len(sel) < 11:
        best = max((i for i in pool if i not in sel), key=lambda i: stats(sel + [i], scn)[1])
        sel.append(best)
        q75, q90, p, mn = stats(sel, scn)
        print(f"   + {names[best]:16s} -> mean {mn:+.4f}  p75 {q75:+.4f}  p90 {q90:+.4f}  P(> main+.04) {p:.2f}")
