"""Known-answer tests for broad-subject support (CPU, memory-light). Run from the project root:
    python tests_broad/test_broad.py [index|model|data|all]
Needs: data/work/events with sub-0 + broad event TSVs, data/index (reference index built before this change),
data/work/mm with Sherlock1 ses-10/ses-11 (sub-0) and the broad sessions from tests_broad/fetch_broad.py,
lb_orig_snapshot/ (unmodified copy of lb/) for the model identity test.
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb import broad, build_index                       # noqa: E402
from lb.data import Index, TrainCrops, EvalSet, collate, eval_units, load_holdout   # noqa: E402

W = os.path.join(ROOT, "data", "work")
REF_INDEX = os.path.join(ROOT, "data", "index")
TMP = tempfile.mkdtemp(prefix="broadtest_", dir=os.environ.get("TMPDIR_BROAD"))
TREE = os.environ.get("BROAD_TREE_DIR")      # dir with tree_serialised*.json (HF API listings), for size estimates


def mm_samples():
    out = {}
    for f in os.listdir(os.path.join(W, "mm")):
        if f.endswith(".npy"):
            out[f[:-4]] = np.load(os.path.join(W, "mm", f), mmap_mode="r").shape[1]
    return out


# ----------------------------------------------------------------------------------------------- index

def test_index_off():
    out = os.path.join(TMP, "index_off")
    build_index.build(os.path.join(W, "events"), out)            # broad_subjects=None (default)
    a, b = np.load(os.path.join(out, "index.npz")), np.load(os.path.join(REF_INDEX, "index.npz"))
    assert sorted(a.files) == sorted(b.files), (a.files, b.files)
    for k in a.files:
        assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), k
    ja, jb = open(os.path.join(out, "index.json"), "rb").read(), open(os.path.join(REF_INDEX, "index.json"), "rb").read()
    assert ja == jb, "index.json differs"
    same_npz = open(os.path.join(out, "index.npz"), "rb").read() == open(os.path.join(REF_INDEX, "index.npz"), "rb").read()
    print(f"[index off] {len(a['onset'])} words: all {len(a.files)} arrays equal (dtype+values), index.json byte-identical "
          f"({len(ja)} B); index.npz byte-identical: {same_npz}")
    return out


def est_samples(meta):
    """Exact n_samples for downloaded sessions, else an estimate from the HF file size (bytes / 1228.6, fitted on
    the downloaded files: 306 x float32 + float32 times + header). Sub-0 sessions that are not downloaded are
    treated as complete (all their words usable), so unit counts refer to the full sub-0 data."""
    n = mm_samples()
    for s in meta["sessions"]:
        if s.get("subject", "0") == "0":
            n.setdefault(s["sid"], 10 ** 9)
    if TREE:
        sizes = {}
        for p in ("serialised", "serialised_competition"):
            for f in json.load(open(os.path.join(TREE, f"tree_{p}.json"))):
                sizes[os.path.basename(f["path"])] = f["size"]
        from lb.common import h5_relpath
        for s in meta["sessions"]:
            if s.get("subject", "0") != "0" and s["sid"] not in n:
                n[s["sid"]] = int(sizes[os.path.basename(h5_relpath(s["task"], s["ses"], s["run"], s["subject"]))] / 1228.6)
    return n


def test_cfg():
    assert broad.subjects_from_cfg({}) is None and broad.subjects_from_cfg({"broad": False, "broad_subjects": [3]}) is None
    d = broad.subjects_from_cfg({"broad": True})
    assert d == [s for s in range(1, 33) if s != 29] and broad.subjects_from_cfg({"broad": True, "broad_subjects": [29, 2]}) == [2, 29]
    ss = broad.broad_sessions([3])
    assert [s["ses"] for s in ss] == ["11", "12"] and all(s["subject"] == "3" for s in ss)
    from lb.common import h5_relpath, events_relpath, repo_of, session_id
    names = set()
    for p in ("events", "serialised", "serialised_competition"):
        if TREE:
            names |= {f["path"] for f in json.load(open(os.path.join(TREE, f"tree_{p}.json")))}
    for s in broad.broad_sessions(broad.ALL_SUBJECTS):
        for rel in (h5_relpath(s["task"], s["ses"], s["run"], s["subject"]), events_relpath(s["task"], s["ses"], s["run"], s["subject"])):
            assert not TREE or rel in names, rel
    assert repo_of("Sherlock1", "5") == "pnpl/LibriBrain2" and repo_of("Sherlock1") == "pnpl/LibriBrain"
    assert h5_relpath("Sherlock1", "11", "2") == "Sherlock1/derivatives/serialised/sub-0_ses-11_task-Sherlock1_run-2_proc-bads+headpos+sss+notch+bp+ds_meg.h5"
    assert session_id("Sherlock1", "11", "2") == "Sherlock1_ses-11_run-2" and session_id("Sherlock1", "11", "1", "7") == "sub-7_Sherlock1_ses-11_run-1"
    print(f"[cfg/paths] default broad subjects: 31 (sub-29 excluded); all 128 broad h5/event paths exist in the HF tree "
          f"listing: {bool(TREE)}; sub-0 paths and sids unchanged")


def test_index_on(ref_off):
    out = os.path.join(TMP, "index_on")
    build_index.build(os.path.join(W, "events"), out, broad_subjects=list(broad.ALL_SUBJECTS))
    a, b = np.load(os.path.join(out, "index.npz")), np.load(os.path.join(ref_off, "index.npz"))
    ja, jb = json.load(open(os.path.join(out, "index.json"))), json.load(open(os.path.join(ref_off, "index.json")))
    n0 = len(b["onset"])
    for k in b.files:                                            # sub-0 rows: unchanged prefix
        assert np.array_equal(a[k][:n0], b[k]), k
    assert ja["vocab"] == jb["vocab"] and ja["train_counts"] == jb["train_counts"] and ja["zones"] == jb["zones"]
    assert ja["sessions"][:len(jb["sessions"])] == jb["sessions"]
    extra = ja["sessions"][len(jb["sessions"]):]
    assert len(extra) == 64 and all(s["part"] == "train" and s["subject"] != "0" for s in extra)
    assert len({s["sid"] for s in ja["sessions"]}) == len(ja["sessions"]), "duplicate sid"
    bw = slice(n0, None)
    assert (a["split"][bw] == 0).all(), "broad words must all be train"
    assert a["sess"][bw].min() >= len(jb["sessions"]) and a["unit"][bw].min() > b["unit"].max()
    print(f"[index on] +{len(a['onset']) - n0} broad words in 64 sessions, all split 0; sub-0 prefix arrays, sessions, "
          f"vocab ({len(ja['vocab'])}), train_counts, zones identical to broad-off")
    # every broad session loaded (exact or estimated lengths) -> eval filter and per-subject inventory
    n = est_samples(ja)
    ix = Index(out, n, os.path.join(W, "mm"))
    br = ix.sess_subj[ix.w["sess"]] != 0
    end = ix.w["onset"] + ix.w["dur"] + 1.0
    assert (end * 250 < ix.n_samples[ix.w["sess"]]).all()
    rows = broad.summary(ix)
    for n_, ns, h, nw in rows:
        print(f"    sub-{n_:2d}: {ns} sessions {h:5.2f} h {nw:5d} words ({nw / max(h, 1e-9) / 3600:.2f} words/s)")
    rate = np.array([r[3] / (r[2] * 3600) for r in rows])
    assert len(rows) == (32 if TREE else len(rows)) and (rate > 1.5).all() and (rate < 4).all(), rate
    v1 = (ix.unit_split == 1)
    sh = {(s["task"], s["ses"]) for s in ix.sessions if s.get("subject", "0") == "0"}
    ex_units = [u for u in np.nonzero(v1 | (ix.unit_split == 2))[0] if ix.eval_ok[u]
                and ix.sessions[ix.unit_sess[u]]["task"] == "Sherlock1" and ix.sessions[ix.unit_sess[u]]["ses"] in ("11", "12")]
    assert not ex_units, "sub-0 Sherlock1 ses-11/12 units left in an eval set"
    assert ("Sherlock1", "11") in sh and ix.eval_excluded == [("Sherlock1", "11"), ("Sherlock1", "12")]
    assert not ix.eval_ok[br[ix.unit_start]].any()               # broad units never evaluated
    for sp, name in ((1, "val"), (2, "test")):
        items = eval_units(ix, sp, "sentence")
        bad = [s for s, _, _, _ in items if ix.sessions[s]["task"] == "Sherlock1" and ix.sessions[s]["ses"] in ("11", "12")]
        assert not bad and all(ix.sess_subj[s] == 0 for s, _, _, _ in items)
        print(f"    {name}: units {int((ix.unit_split == sp).sum())} -> {int(((ix.unit_split == sp) & ix.eval_ok).sum())} "
              f"after the eval filter; eval_units(sentence) items {len(items)}, no Sherlock1 ses-11/12")
    return out


# ----------------------------------------------------------------------------------------------- model

def fake_batch(B=3, T=750, Q=4, seed=0, subj=None):
    import torch
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 306, T, generator=g)
    xmask = torch.ones(B, T, dtype=torch.bool)
    xmask[1, 500:] = False
    q = torch.rand(B, Q, generator=g) * 2.0
    qmask = torch.ones(B, Q, dtype=torch.bool)
    qmask[2, 3] = False
    b = dict(x=x, xmask=xmask, q=q, qmask=qmask)
    if subj is not None:
        b["subj"] = torch.tensor(subj, dtype=torch.long)
    return b


def test_model():
    import torch
    sys.path.insert(0, ROOT)
    import lb_orig_snapshot.model as om
    import lb.model as nm
    # 1. subject_embed none == unmodified model: same params, same init for the same seed, same forward
    for arch, cfg in (("A1", dict(arch="A1", d=64, depth=2, heads=2)), ("A0", dict(arch="A0"))):
        torch.manual_seed(0)
        m0 = om.build_model(cfg, 2001)
        torch.manual_seed(0)
        m1 = nm.build_model({**cfg, "subject_embed": "none"}, 2001)
        p0, p1 = sum(p.numel() for p in m0.parameters()), sum(p.numel() for p in m1.parameters())
        sd0, sd1 = m0.state_dict(), m1.state_dict()
        assert p0 == p1 and list(sd0) == list(sd1) and all(torch.equal(sd0[k], sd1[k]) for k in sd0)
        b = fake_batch(subj=[0, 3, 17])
        for mode in ("eval", "train"):
            getattr(m0, mode)(); getattr(m1, mode)()
            torch.manual_seed(1); o0 = m0(b)
            torch.manual_seed(1); o1 = m1(b)
            assert torch.equal(o0, o1), (arch, mode)
        print(f"[model none] {arch}: params {p0} == {p1}, state_dict equal, forward bit-identical (eval and train/dropout)")
    # 2. binary / per_subject: subject changes every query; gradient reaches the embedding
    for arch in ("A1", "A0"):
        for mode in ("binary", "per_subject"):
            torch.manual_seed(0)
            m = nm.build_model(dict(arch=arch, d=64, depth=2, heads=2, subject_embed=mode), 2001).eval()
            if arch == "A0":
                with torch.no_grad():
                    m.subj_bias.weight.normal_(0, 0.1)            # zero-init bias: give it values for the test
            o_main = m(fake_batch(subj=[0, 0, 0]))
            o_b5 = m(fake_batch(subj=[5, 5, 5]))
            o_b9 = m(fake_batch(subj=[9, 9, 9]))
            qm = fake_batch()["qmask"]
            diff = (o_main - o_b5).abs().amax(-1)[qm]                  # per real query
            same_other = torch.equal(o_b5, o_b9)
            assert (diff > 0).all(), (arch, mode, diff)
            assert same_other == (mode == "binary"), (arch, mode)
            m.train()
            out = m(fake_batch(subj=[0, 5, 5]))
            out[fake_batch()["qmask"]].square().mean().backward()
            emb = m.subj if arch == "A1" else m.subj_bias
            gn = emb.weight.grad.norm(dim=1)
            used = [0, 1] if mode == "binary" else [0, 5]
            assert (gn[used] > 0).all() and (gn.sum() - gn[used].sum()) == 0
            n_extra = emb.weight.numel()
            print(f"[model {mode:11s}] {arch}: {emb.num_embeddings} ids, +{n_extra} params; main vs sub-5 changes all "
                  f"{int(qm.sum())} queries (min |dlogit| {diff.min():.2e}); sub-5 vs sub-9 identical: {same_other}; "
                  f"grad on used rows {gn[used].tolist()}, unused rows 0")
    # 3. tokens: the vector is added to every patch and query token (hook on the encoder input)
    torch.manual_seed(0)
    m = nm.ViT1D(2001, d=64, depth=1, heads=2, subject_embed="per_subject").eval()
    cap = {}
    h = m.enc.register_forward_pre_hook(lambda mod, args, kw: cap.__setitem__("z", args[0].clone()), with_kwargs=True)
    m(fake_batch(subj=[0, 0, 0])); z0 = cap["z"]
    m(fake_batch(subj=[7, 7, 7])); z7 = cap["z"]
    h.remove()
    d = z7 - z0
    expect = (m.subj.weight[7] - m.subj.weight[0])
    assert torch.allclose(d, expect.expand_as(d), atol=1e-6)
    print(f"[model tokens] encoder input differs by exactly emb[7]-emb[0] on all {d.shape[1]} tokens (patches + queries)")


# ----------------------------------------------------------------------------------------------- data

def test_data(index_on_dir):
    import torch
    n = mm_samples()
    want = ["Sherlock1_ses-10_run-1", "Sherlock1_ses-11_run-2", "sub-1_Sherlock1_ses-11_run-1",
            "sub-13_Sherlock1_ses-12_run-1", "sub-23_Sherlock1_ses-11_run-1", "sub-23_Sherlock1_ses-12_run-1"]
    ix = Index(index_on_dir, {k: v for k, v in n.items() if k in want}, os.path.join(W, "mm"))
    print(f"[data] loaded sessions: " + ", ".join(f"{ix.sessions[i]['sid']} ({ix.n_samples[i] / 250 / 60:.1f} min)"
                                                for i in np.nonzero(ix.n_samples)[0]))
    rows = broad.summary(ix)
    # truncated sessions: words beyond the recording are dropped, the rest kept
    for i in np.nonzero(ix.n_samples)[0]:
        s = ix.sessions[i]
        if s.get("subject", "0") != "0":
            kept = int((ix.w["sess"] == i).sum())
            print(f"    {s['sid']}: {kept} words inside the {ix.n_samples[i] / 250:.0f} s recording")
    # eval filter: broad ses-11 loaded -> sub-0 Sherlock1 ses-11 val units excluded
    v_all, v_ok = int((ix.unit_split == 1).sum()), int(((ix.unit_split == 1) & ix.eval_ok).sum())
    assert v_all > 0 and v_ok == 0 and eval_units(ix, 1, "sentence") == []
    print(f"    eval filter (broad ses-11 loaded): val units {v_all} -> {v_ok}; excluded {ix.eval_excluded}")
    ix12 = Index(index_on_dir, {k: v for k, v in n.items() if k in want and "ses-11_run-1" not in k},
                 os.path.join(W, "mm"))
    assert ix12.eval_excluded == [("Sherlock1", "12")] and ((ix12.unit_split == 1) & ix12.eval_ok).sum() == (ix12.unit_split == 1).sum()
    print(f"    eval filter (only broad ses-12 loaded): excluded {ix12.eval_excluded}, val units kept "
          f"{int(((ix12.unit_split == 1) & ix12.eval_ok).sum())}/{int((ix12.unit_split == 1).sum())}")
    # trainsub (split 0 eval) uses only sub-0 units, identical to the broad-off selection
    ix_off = Index(os.path.join(TMP, "index_off"), {k: v for k, v in n.items() if not k.startswith("sub-")}, os.path.join(W, "mm"))
    a = eval_units(ix, 0, "sentence", max_units=10, seed=1)
    b = eval_units(ix_off, 0, "sentence", max_units=10, seed=1)
    assert [(s, t0, t1, sl.start, sl.stop) for s, t0, t1, sl in a] == [(s, t0, t1, sl.start, sl.stop) for s, t0, t1, sl in b]
    print(f"    trainsub eval items identical with and without broad data ({len(a)} items)")
    # subj carried by every producer
    es = EvalSet(ix12, eval_units(ix12, 1, "sentence", max_units=3))
    bt = collate([es[i] for i in range(len(es))])
    assert bt["subj"].dtype == torch.long and (bt["subj"] == 0).all()
    tc = TrainCrops(ix, seed=0)
    it = iter(tc)
    exs = [next(it) for _ in range(400)]
    sj = np.array([e["subj"] for e in exs])
    unit_share = float((ix.sess_subj[ix.unit_sess[tc.units]] != 0).mean())
    bt = collate(exs[:8])
    assert bt["subj"].shape == (8,) and set(np.unique(sj)) <= {0, 1, 13, 23}
    print(f"    TrainCrops(broad_weight=None): broad crop share {np.mean(sj != 0):.3f} vs broad unit share {unit_share:.3f} "
          f"(n=400); subjects seen {sorted(set(sj.tolist()))}; collate subj {bt['subj'].tolist()}")
    for wgt in (0.0, 0.25, 0.8):
        tc = TrainCrops(ix, seed=0)
        tc.broad_weight = wgt
        it = iter(tc)
        t0 = time.time()
        sj = np.array([next(it)["subj"] for _ in range(1000)])
        dt = (time.time() - t0) / 1000
        lo, hi = wgt - 4 * np.sqrt(wgt * (1 - wgt) / 1000) - 0.01, wgt + 4 * np.sqrt(wgt * (1 - wgt) / 1000) + 0.01
        assert lo <= np.mean(sj != 0) <= hi, (wgt, np.mean(sj != 0))
        print(f"    TrainCrops(broad_weight={wgt}): broad share {np.mean(sj != 0):.3f} (n=1000), {dt * 1e3:.2f} ms/crop")
    tc = TrainCrops(ix, seed=0)                                  # as in train.run: attribute set before workers start
    dl = torch.utils.data.DataLoader(tc, batch_size=8, collate_fn=collate, num_workers=2, persistent_workers=True)
    tc.broad_weight = 0.8
    sj = torch.cat([bt["subj"] for bt, _ in zip(dl, range(100))]).numpy()
    assert 0.74 <= np.mean(sj != 0) <= 0.86, np.mean(sj != 0)
    print(f"    DataLoader(2 workers) with broad_weight 0.8: broad share {np.mean(sj != 0):.3f} (n={len(sj)})")
    del dl
    it = iter(TrainCrops(ix, seed=0))
    t0 = time.time()
    for _ in range(1000):
        next(it)
    print(f"    TrainCrops(broad_weight=None): {(time.time() - t0):.2f} ms/crop")
    # broad crops come from the broad memmap with its own scaling: robust stats of the memmap ~ (0, 1)
    for sid in ("sub-23_Sherlock1_ses-11_run-1", "sub-13_Sherlock1_ses-12_run-1"):
        mm = np.load(os.path.join(W, "mm", sid + ".npy"), mmap_mode="r")
        x = np.asarray(mm[:, ::50], dtype=np.float32)
        med = np.median(x, 1)
        mad = np.median(np.abs(x - med[:, None]), 1) * 1.4826
        print(f"    {sid}: per-channel median |max| {np.abs(med).max():.3f}, MAD-sigma {mad.min():.2f}..{mad.max():.2f} (expect ~0, ~1)")
        assert np.abs(med).max() < 0.1 and 0.85 < mad.min() and mad.max() < 1.15
    # holdout: subject 0 on every example
    exs, n_rows = load_holdout(os.path.join(W, "holdout"))
    assert all(e["subj"] == 0 for e in exs) and (collate(exs[:5])["subj"] == 0).all()
    print(f"    holdout: {len(exs)} examples / {n_rows} rows, all subj 0")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"tmp dir {TMP}")
    test_cfg()
    if what in ("index", "data", "all"):
        off = test_index_off()
        on = test_index_on(off)
    if what in ("model", "all"):
        test_model()
    if what in ("data", "all"):
        test_data(on)
    print("BROAD TESTS PASSED")
