"""Choose up to 10 final submissions maximising E[max private score] (best-of rule) with a Monte-Carlo model:
private score_i = mu_i + eps_i, eps ~ N(0, Sigma), sigma = 0.031 (672 rows), rho_ij = 0.98 - 1.20 * d_ij
(d = top-10 disagreement on holdout SENTENCE rows, measured between the candidate files). mu_i relative to the 0.667
file under three scenarios: VAL (validation where available), PUB (public where available; else validation) and MIX
(average). Unknown values get a default with extra uncertainty (sd .02 added as mu noise per draw).
Usage: python analysis/select10.py"""
import csv, os
import numpy as np
S = "/tmp/claude-1000/-home-rumo-Work-python/5a295dee-a253-4877-81ce-2393e61b71ef/scratchpad"
C = {  # name: (file, mu_val, mu_pub)   (relative to the 0.667 file; None = unknown)
    "main+iso":      ("submissions/sub_base3ph3_dasc075_avail1.5_shift0.06_t1_isoexpert.csv", 0.0, 0.0),
    "16":            ("submissions/sub_old6ph10new_dasc075_avail1.5_shift0.06_t1.csv", 0.011, -0.050),
    "LM.5 wide":     ("submissions/sub_v2_lm0.5_debias_wide.csv", -0.130, 0.021),
    "LM.5 narrow":   ("submissions/sub_v2_lm0.5_debias.csv", -0.120, 0.009),
    "LM.1":          ("submissions/sub_v2_lm0.1_debias.csv", -0.016, -0.015),
    "LM1.0":         ("submissions/sub_v2_lm1.0_debias.csv", -0.250, -0.032),
    "LM.5 wide on16": ("submissions/sub_old6ph10new_lm0.5_debias_wide.csv", -0.120, None),
    "timing-only":   ("submissions/sub_plain_zero_meg_seed0_t075_t05.csv", -0.200, -0.024),
    "dascoli alone": ("submissions/sub_dascoli_all_alone.csv", -0.100, -0.090),
    "no dasc (shift)": ("submissions/sub_base3ph3_shift0.06_t1.csv", -0.009, -0.023),
    "dasc no avail": ("submissions/sub_base3ph3_dasc075_shift0.06_t1.csv", -0.005, -0.013),
    "single ph_fill_s13": (f"{S}/sweep/ph_fill_s13.csv", -0.024 - 0.009, None),
    "single emb1_s1": (f"{S}/sweep/emb1_s1.csv", -0.019 - 0.009, None),
    "single base_s0": (f"{S}/sweep/base_s0.csv", -0.027 - 0.009, -0.049),
    "single dur1_s2": (f"{S}/sweep/dur1_s2.csv", -0.026 - 0.009, None),
}
def load(p): return np.array([[float(x) for x in r[1:51]] for r in list(csv.reader(open(p)))[1:]])[:868]
names = [n for n in C if os.path.exists(C[n][0])]
T = {n: np.argsort(-load(C[n][0]), 1)[:, :10] for n in names}
N = len(names)
D = np.zeros((N, N))
for i in range(N):
    for j in range(i + 1, N):
        D[i, j] = D[j, i] = 1 - np.mean([len(set(a) & set(b)) for a, b in zip(T[names[i]], T[names[j]])]) / 10
R = np.clip(0.98 - 1.20 * D, 0.05, 1.0); np.fill_diagonal(R, 1.0)
w, V = np.linalg.eigh(R); R = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
sig = 0.031
rng = np.random.default_rng(0)
E = rng.multivariate_normal(np.zeros(N), sig ** 2 * R, size=20000)
def mus(scn):
    m, unc = [], []
    for n in names:
        _, v, p = C[n]
        if scn == "VAL": x = v
        elif scn == "PUB": x = p if p is not None else v
        else: x = v if p is None else 0.5 * (v + p)
        m.append(x); unc.append(0.0 if (scn != "MIX" or p is None) else abs(v - p) / 2)
    return np.array(m), np.array(unc)
def emax(sel, scn):
    m, u = mus(scn)
    mu_draw = m[None, sel] + rng.normal(0, 1, (E.shape[0], len(sel))) * u[None, sel]
    return float(np.mean(np.max(mu_draw + E[:, sel], 1)))
for scn in ():
    sel = [names.index("main+iso")]
    print(f"\n{scn}: greedy selection (E[max] relative to the 0.667 file; first = main pick)")
    print(f"   1. main+iso                E[max] {emax(sel, scn):+.4f}")
    while len(sel) < 10:
        best = max((i for i in range(N) if i not in sel), key=lambda i: emax(sel + [i], scn))
        g = emax(sel + [best], scn) - emax(sel, scn); sel.append(best)
        print(f"  {len(sel):2d}. {names[best]:22s} E[max] {emax(sel, scn):+.4f}  (+{g:.4f}; disagreement with main {D[sel[0], best]:.2f})")


def proposed():
    iso = 0.010                                       # expert isolated rows on ~92 of ~672 private rows
    P = [("main+iso", iso), ("LM.5 wide", iso), ("LM.5 narrow", iso), ("16", iso), ("timing-only", iso), ("LM1.0", iso),
         ("LM.5 wide", 0.0), ("main+iso", 0.0), ("dasc no avail", 0.0), ("no dasc (shift)", 0.0)]
    idx = [names.index(n) for n, _ in P]
    for scn in ("VAL", "MIX", "PUB"):
        m, u = mus(scn)
        mu = np.array([m[i] + adj - (0.0 if n == "main+iso" and adj == 0 else (0 if adj else iso)) for (n, adj), i in zip(P, idx)])
        mu = np.array([m[i] + (0.0 if n == "main+iso" and adj == 0 else (adj if adj != 0 else 0.0)) - (0.0 if (n == "main+iso" and adj == 0) or adj else 0.0) for (n, adj), i in zip(P, idx)])
        draws = mu[None] + rng.normal(0, 1, (E.shape[0], len(idx))) * u[idx][None] + E[:, idx]
        print(f"{scn}: proposed 10 -> E[max] = main + {np.mean(draws.max(1)):+.4f}; main alone + 0 (sd of max {draws.max(1).std():.3f}); "
              f"P(max beats main alone by > .02) {np.mean(draws.max(1) - E[:, idx[0]] > 0.02):.2f}")


# proposed()


def dist(anchor=0.62):
    iso = 0.010
    P = [("main+iso", iso), ("LM.5 wide", iso), ("LM.5 narrow", iso), ("16", iso), ("timing-only", iso), ("LM1.0", iso),
         ("LM.5 wide", 0.0), ("main+iso", 0.0), ("dasc no avail", 0.0), ("no dasc (shift)", 0.0)]
    idx = [names.index(n) for n, _ in P]
    m, _ = mus("VAL")
    mu = np.array([m[i] + a for (n, a), i in zip(P, idx)])
    X = mu[None] + E[:, idx]
    main, best = anchor - iso + X[:, 0], anchor - iso + X.max(1)
    which = np.bincount(X.argmax(1), minlength=len(idx)) / len(X)
    q = [5, 25, 50, 75, 95]
    print(f"VALIDATION scenario, absolute private score (anchor main = {anchor}):")
    print("   main alone : " + "  ".join(f"p{p} {np.percentile(main, p):.3f}" for p in q) + f"  mean {main.mean():.3f}")
    print("   best of 10 : " + "  ".join(f"p{p} {np.percentile(best, p):.3f}" for p in q) + f"  mean {best.mean():.3f}")
    bins = np.arange(0.54, 0.73, 0.01)
    hm, _ = np.histogram(main, bins); hb, _ = np.histogram(best, bins)
    print("   score   main alone                      best of 10")
    for lo, a, b in zip(bins[:-1], hm, hb):
        print(f"   {lo:.2f}   {'#' * int(60 * a / len(X)):30s}  {'#' * int(60 * b / len(X))}")
    print("   which submission is the best one: " + ", ".join(f"{n}{'' if a else '(old iso)'} {w:.2f}" for (n, a), w in zip(P, which)))


dist()
