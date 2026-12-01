"""Counterfactual: how much could 10 deliberately disagreeing submissions have gained from leaderboard noise?

Inputs (measured earlier, analysis/diversity_cf.py on pooled val+test): pairs (top-10 disagreement d with the joint
ensemble, accuracy deficit Delta) for mixtures J + w*X and single models -> lower envelope Delta(d) = the cheapest known
way to buy disagreement. Score model: private score_i = mu - Delta_i + eps_i, sigma = 0.05, corr(eps_i, eps_j) =
0.98 - 1.20 * d_ij (fitted earlier). Portfolio: the main pick (Delta 0) + 9 files at a common disagreement level d
with the main pick and with each other (exchangeable). For each d: E[max] - mu, 90th percentile, P(max > mu + 0.10).
Usage: python analysis/diversity_optimum.py
"""
import numpy as np

PAIRS = [  # (d, Delta) measured: mixtures J + w*D / C(LM) / I and single models (diversity_cf.py output)
    (0.088, -0.008), (0.146, 0.003), (0.228, 0.036), (0.224, 0.039), (0.354, 0.093), (0.470, 0.173),
    (0.207, 0.044), (0.331, 0.095), (0.458, 0.178), (0.126, 0.019), (0.181, 0.028), (0.232, 0.036),
    (0.238, 0.026), (0.208, 0.016), (0.0, 0.0)]
SIGMA, K, DRAWS = 0.05, 10, 200000


def envelope(d):
    """cheapest measured Delta at disagreement >= d (monotone lower envelope, linear interpolation)"""
    pts = sorted(PAIRS)
    xs = np.array([p[0] for p in pts])
    ys = np.array([max(0.0, p[1]) for p in pts])
    env = np.array([ys[xs >= x].min() for x in xs])
    return float(np.interp(d, xs, env))


def portfolio(d, delta, rng):
    rho = max(0.0, 0.98 - 1.20 * d)
    C = np.full((K, K), rho)
    np.fill_diagonal(C, 1.0)
    E = rng.multivariate_normal(np.zeros(K), SIGMA ** 2 * C, size=DRAWS)
    mu = np.r_[0.0, np.full(K - 1, -delta)]
    X = (mu[None] + E).max(1)
    return X.mean(), np.percentile(X, 90), np.mean(X > 0.10)


def main():
    rng = np.random.default_rng(0)
    base = portfolio(0.0, 0.0, rng)
    print(f"sigma {SIGMA}, {K} submissions; identical copies: E[max] {base[0]:+.4f}, p90 {base[1]:+.4f}, P(>+0.10) {base[2]:.3f}")
    print(f"{'d':>5s} {'rho':>5s} {'Delta(d)':>9s} | {'E[max]':>7s} {'p90':>7s} {'P(>+.10)':>8s} | zero-cost diversity: E[max] P(>+.10)")
    best = None
    for d in np.round(np.arange(0.0, 0.50, 0.04), 2):
        dl = envelope(d)
        m, q, p = portfolio(d, dl, rng)
        m0, _, p0 = portfolio(d, 0.0, rng)
        print(f"{d:5.2f} {max(0, .98 - 1.2 * d):5.2f} {dl:9.3f} | {m:+7.4f} {q:+7.4f} {p:8.3f} | {m0:+.4f} {p0:.3f}")
        if best is None or p > best[3]:
            best = (d, dl, m, p)
    print(f"OPTIMUM for P(beat main by > .10): d = {best[0]:.2f}, accept Delta = {best[1]:.3f} per file "
          f"-> E[max] {best[2]:+.4f}, P {best[3]:.3f}")


if __name__ == "__main__":
    main()
