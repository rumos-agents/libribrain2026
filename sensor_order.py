"""Is there spatial information in the channel order of the 306-sensor array?

Channel order (from the h5): triplets per location: MEGxxx1 (mag), MEGxxx2, MEGxxx3 (grads); 102 locations.
Positions: MNE 'Vectorview-all' 2D layout in the same channel order (bundled by pnpl).

Measures:
  1. index distance vs physical distance between the 102 locations
  2. how often index-adjacent locations are physical neighbours (vs random)
  3. signal correlation: same triplet / index-adjacent location / physical-neighbour / random pairs
Memory-light: reads 3 x 60 s chunks of one recording.
"""
import numpy as np
import h5py
from scipy.stats import spearmanr

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/data/"
H5 = ROOT + "train/sub-0_ses-10_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5"


def main():
    pos = np.load(ROOT + "sensor_positions_clinical.npy").astype(np.float64)
    with h5py.File(H5) as f:
        names = [n.strip() for n in f.attrs["channel_names"].split(",")]
        types = np.array([t.strip() for t in f.attrs["channel_types"].split(",")])
        d = f["data"]
        X = np.concatenate([d[:, s:s + 15000] for s in (20000, 90000, 160000)], axis=1).astype(np.float64)
    assert all(n[:-1] == names[3 * (i // 3)][:-1] for i, n in enumerate(names)), "not grouped in triplets"
    print("first names:", names[:9], "... last:", names[-3:])
    loc = pos[0::3]  # magnetometer position per location
    n = len(loc)
    D = np.linalg.norm(loc[:, None] - loc[None], axis=-1)
    I = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    iu = np.triu_indices(n, 1)
    rho = spearmanr(I[iu], D[iu]).correlation
    print(f"\n1. Spearman(index distance, physical distance) over location pairs: {rho:.3f}")
    nn6 = np.argsort(D, axis=1)[:, 1:7]
    adj_is_nn = np.mean([(i + 1) in nn6[i] for i in range(n - 1)])
    print(f"2. index-adjacent location is among its 6 physical nearest neighbours: {adj_is_nn:.2f} (random chance: {6/(n-1):.2f})")
    jumps = [(names[3*i][:7], names[3*(i+1)][:7], round(D[i, i+1] / np.median(D[iu]), 2)) for i in range(n - 1)]
    big = [j for j in jumps if j[2] > 0.5]
    print(f"   index-adjacent pairs farther apart than half the median pair distance: {len(big)} of {n-1}, e.g. {big[:6]}")

    # 3. signal correlations (grads only for location pairs, use the first grad of each triplet)
    C = np.corrcoef(X)
    A = np.abs(C)
    trip = np.mean([A[3*i, 3*i+1] for i in range(n)] + [A[3*i+1, 3*i+2] for i in range(n)])
    g = np.arange(n) * 3 + 1
    Ag = A[np.ix_(g, g)]
    idx_adj = np.mean([Ag[i, i + 1] for i in range(n - 1)])
    phys_nn = np.mean([Ag[i, nn6[i, 0]] for i in range(n)])
    rnd = Ag[iu].mean()
    print(f"\n3. mean |signal corr|: within triplet={trip:.3f}  grad of index-adjacent location={idx_adj:.3f}  "
          f"grad of physical nearest location={phys_nn:.3f}  random location pair={rnd:.3f}")


if __name__ == "__main__":
    main()
