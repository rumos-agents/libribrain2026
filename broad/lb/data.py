"""Data: HF download -> per-session robust-scaled fp16 memmaps; train crop sampler; eval units; holdout.

Every example is a crop of continuous MEG (306 x T, T <= MAX_T) plus query times (s, relative to the
crop start) and labels. A crop of one word with a 1 s window is the isolated-word format; a crop from
the first onset of a run of words to the last offset + 1 s is the sentence format.
"""
import json
import os
import time
import urllib.request
import concurrent.futures as cf

import numpy as np
import torch

from .broad import eval_unit_mask, session_subjects
from .common import HOLDOUT_REPO, N_CH, SFREQ, h5_relpath, events_relpath, repo_of

MAX_T = int(6.0 * SFREQ)   # 6 s crop cap
TAIL = 1.0                 # seconds after the last word's offset (matches holdout sentence_extra_end_s)
CLIP = 10.0                # robust-z clip


# ----------------------------------------------------------------------------- download / convert

def _get(url, dst, tries=4):
    for k in range(tries):
        try:
            tmp = dst + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
            return dst
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"retry {url}: {e}", flush=True)
            time.sleep(5 * (k + 1))


def fetch_events(sessions, events_dir, threads=8):
    os.makedirs(events_dir, exist_ok=True)
    jobs = []
    for s in sessions:
        rel = events_relpath(s["task"], s["ses"], s["run"], s.get("subject", "0"))
        dst = os.path.join(events_dir, os.path.basename(rel))
        if not os.path.exists(dst):
            jobs.append((f"https://huggingface.co/datasets/{repo_of(s['task'], s.get('subject', '0'))}/resolve/main/{rel}", dst))
    with cf.ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda j: _get(*j), jobs))


def robust_scale_params(read_block, n_samples, stride=10, block=50000):
    """Per-channel median and MAD-sigma from a strided subsample."""
    parts = [read_block(s, min(n_samples, s + block))[:, ::stride] for s in range(0, n_samples, block)]
    x = np.concatenate(parts, axis=1).astype(np.float64)
    med = np.median(x, axis=1)
    mad = np.median(np.abs(x - med[:, None]), axis=1) * 1.4826
    mad[mad <= 0] = 1.0
    return med.astype(np.float32), mad.astype(np.float32)


def convert_h5(h5_path, out_path, block=50000):
    import h5py
    with h5py.File(h5_path, "r") as f:
        d = f["data"]
        assert d.shape[0] == N_CH, d.shape
        assert abs(float(f.attrs["sample_frequency"]) - SFREQ) < 1e-6
        n = d.shape[1]
        med, sig = robust_scale_params(lambda a, b: d[:, a:b], n)
        mm = np.lib.format.open_memmap(out_path + ".part", mode="w+", dtype=np.float16, shape=(N_CH, n))
        for s in range(0, n, block):
            x = (d[:, s:s + block] - med[:, None]) / sig[:, None]
            mm[:, s:s + block] = np.clip(x, -CLIP, CLIP).astype(np.float16)
        mm.flush()
        del mm
    os.replace(out_path + ".part", out_path)
    return n


def prepare_sessions(sessions, h5_dir, mm_dir, threads=6, keep_h5=False, log=print):
    """Download each session's h5 and convert to a scaled fp16 .npy memmap. Returns {sid: n_samples}."""
    os.makedirs(h5_dir, exist_ok=True)
    os.makedirs(mm_dir, exist_ok=True)
    done, todo = {}, []
    for s in sessions:
        out = os.path.join(mm_dir, s["sid"] + ".npy")
        if os.path.exists(out):
            done[s["sid"]] = np.load(out, mmap_mode="r").shape[1]
        else:
            todo.append(s)
    t0 = time.time()

    def dl(s):
        rel = h5_relpath(s["task"], s["ses"], s["run"], s.get("subject", "0"))
        dst = os.path.join(h5_dir, os.path.basename(rel))
        if not os.path.exists(dst):
            _get(f"https://huggingface.co/datasets/{repo_of(s['task'], s.get('subject', '0'))}/resolve/main/{rel}", dst)
        return s, dst

    with cf.ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(dl, s) for s in todo]
        for i, fu in enumerate(cf.as_completed(futs)):
            try:
                s, h5 = fu.result()
                done[s["sid"]] = convert_h5(h5, os.path.join(mm_dir, s["sid"] + ".npy"))
                if not keep_h5:
                    os.remove(h5)
            except Exception as e:  # noqa: BLE001
                log(f"SESSION FAILED: {e!r}")
            if (i + 1) % 10 == 0 or i + 1 == len(futs):
                log(f"prepared {i + 1}/{len(futs)} sessions in {time.time() - t0:.0f}s")
    return done


# ----------------------------------------------------------------------------- index

class Index:
    def __init__(self, index_dir, n_samples, mm_dir):
        z = np.load(os.path.join(index_dir, "index.npz"))
        self.w = {k: z[k] for k in z.files}
        meta = json.load(open(os.path.join(index_dir, "index.json")))
        self.sessions = meta["sessions"]
        self.vocab = meta["vocab"]
        self.train_counts = meta["train_counts"]
        self.zones = {int(k): np.array(v) for k, v in meta["zones"].items()}
        self.mm_dir = mm_dir
        self.n_samples = np.array([n_samples.get(s["sid"], 0) for s in self.sessions])
        # keep only words fully inside an available recording
        end = self.w["onset"] + self.w["dur"] + TAIL
        ok = (self.n_samples[self.w["sess"]] > 0) & (self.w["onset"] >= 0) & (end * SFREQ < self.n_samples[self.w["sess"]])
        self.w = {k: v[ok] for k, v in self.w.items()}
        # unit boundaries (words are grouped by unit and sorted by onset within unit)
        u = self.w["unit"]
        starts = np.r_[0, np.nonzero(np.diff(u))[0] + 1]
        self.unit_start = starts
        self.unit_len = np.diff(np.r_[starts, len(u)])
        self.unit_split = self.w["split"][starts]
        self.unit_sess = self.w["sess"][starts]
        self.label_prior = np.array([self.train_counts.get(v, 0) for v in self.vocab], dtype=np.float64) + 1.0
        # subjects (lb/broad.py): per-session subject number (0 = main); eval sets use only units with
        # eval_ok (sub-0, minus sub-0 texts heard in a loaded broad session)
        self.sess_subj = session_subjects(self.sessions)
        self.eval_ok, self.eval_excluded = eval_unit_mask(self)

    def memmap(self, sess):
        return np.load(os.path.join(self.mm_dir, self.sessions[sess]["sid"] + ".npy"), mmap_mode="r")

    def in_zone(self, sess, a, b):
        z = self.zones.get(int(sess))
        if z is None:
            return False
        return bool(np.any((z[:, 0] < b) & (z[:, 1] > a)))


# ----------------------------------------------------------------------------- examples

def make_example(mm, t0, t1, onsets, labels, v50):
    """Cut [t0, t1) seconds; queries at onsets relative to t0."""
    a = int(round(t0 * SFREQ))
    b = min(int(round(t1 * SFREQ)), a + MAX_T)
    x = np.asarray(mm[:, a:b], dtype=np.float32)
    q = np.asarray(onsets, dtype=np.float32) - np.float32(a / SFREQ)
    keep = q < (b - a) / SFREQ - 0.05
    return dict(x=x, q=q[keep], y=np.asarray(labels)[keep], v50=np.asarray(v50)[keep])


class TrainCrops(torch.utils.data.IterableDataset):
    """Random crops from train units (sentences / utterances), never crossing a unit boundary.
    Mixture (probabilities from `mix`):
      single: one random word, 1 s window from its onset (isolated-word format)
      start : starts at the unit's FIRST word (after silence, like the holdout); the whole unit if it
              has <= max_words words, else its first k ~ U{1..max_words} words
      mid   : k ~ U{1..max_words} consecutive words starting anywhere in the unit
    Crops end at the last word's offset + 1 s. Onset jitter on crop start and on query times."""

    def __init__(self, index, max_words=9, mix=None, jitter=0.04, q_jitter=0.02, seed=0):
        self.ix, self.max_words = index, max_words
        mix = mix or dict(single=0.2, start=0.5, mid=0.3)
        tot = sum(mix.values())
        self.p = np.array([mix.get("single", 0), mix.get("start", 0), mix.get("mid", 0)], dtype=np.float64) / tot
        self.jitter, self.q_jitter, self.seed = jitter, q_jitter, seed
        self.units = np.nonzero(index.unit_split == 0)[0]

    # broad_weight (set by train.run from cfg): None -> uniform over all train units (identical to the subject-
    # free sampler; broad share = broad unit share); else a crop comes from a broad-subject unit with this prob.
    broad_weight = None

    def _unit(self, rng):
        if self.broad_weight is None:
            return self.units[rng.integers(len(self.units))]
        if getattr(self, "_pools", None) is None:
            is_b = self.ix.sess_subj[self.ix.unit_sess[self.units]] != 0
            self._pools = (self.units[~is_b], self.units[is_b])
        main, br = self._pools
        pool = br if len(br) and rng.random() < self.broad_weight else main
        return pool[rng.integers(len(pool))]

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919 + int(time.time()))
        cache = {}
        w = self.ix.w
        while True:
            u = self._unit(rng)
            st, ln, sess = self.ix.unit_start[u], self.ix.unit_len[u], self.ix.unit_sess[u]
            mode = rng.choice(3, p=self.p)
            if mode == 0:                                   # single word
                k = 1
                i0 = st + int(rng.integers(0, ln))
            elif mode == 1:                                 # sentence start
                k = ln if ln <= self.max_words else int(rng.integers(1, self.max_words + 1))
                i0 = st
            else:                                           # mid-sentence run
                k = min(int(rng.integers(1, self.max_words + 1)), ln)
                i0 = st + int(rng.integers(0, ln - k + 1))
            sl = slice(i0, i0 + k)
            on, du = w["onset"][sl], w["dur"][sl]
            t0 = on[0] + rng.uniform(-self.jitter, self.jitter)
            t1 = t0 + 1.0 if mode == 0 else on[-1] + du[-1] + TAIL
            if t0 < 0 or self.ix.in_zone(sess, t0, t1) or t1 * SFREQ >= self.ix.n_samples[sess]:
                continue
            if sess not in cache:
                if len(cache) > 64:
                    cache.clear()
                cache[sess] = self.ix.memmap(sess)
            qj = on + rng.normal(0, self.q_jitter, size=k)
            ex = make_example(cache[sess], t0, t1, qj, w["label"][sl], w["v50"][sl])
            if len(ex["q"]) == 0:
                continue
            ex["subj"] = int(self.ix.sess_subj[sess])
            yield ex


def eval_units(index, split, mode, max_words=8, max_units=None, seed=0):
    """Deterministic eval examples. mode='sentence': each unit chunked into runs of <= max_words words,
    crop [first onset, last offset + 1 s]. mode='word': every vocab50 word, 1 s window, one query."""
    w = index.w
    rng = np.random.default_rng(seed)
    units = np.nonzero((index.unit_split == split) & index.eval_ok)[0]
    if max_units is not None and len(units) > max_units:
        units = np.sort(rng.choice(units, max_units, replace=False))
    out = []
    for u in units:
        st, ln, sess = index.unit_start[u], index.unit_len[u], index.unit_sess[u]
        if mode == "sentence":
            for c in range(st, st + ln, max_words):
                sl = slice(c, min(c + max_words, st + ln))
                out.append((sess, w["onset"][sl][0], w["onset"][sl][-1] + w["dur"][sl][-1] + TAIL, sl))
        else:
            for i in range(st, st + ln):
                if w["v50"][i] >= 0:
                    out.append((sess, w["onset"][i], w["onset"][i] + 1.0, slice(i, i + 1)))
    return out


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, index, items):
        self.ix, self.items, self.cache = index, items, {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sess, t0, t1, sl = self.items[i]
        if sess not in self.cache:
            self.cache[sess] = self.ix.memmap(sess)
        w = self.ix.w
        ex = make_example(self.cache[sess], t0, t1, w["onset"][sl], w["label"][sl], w["v50"][sl])
        ex["subj"] = int(self.ix.sess_subj[sess])
        return ex


def collate(batch):
    B = len(batch)
    T = max(b["x"].shape[1] for b in batch)
    Q = max(len(b["q"]) for b in batch)
    x = torch.zeros(B, N_CH, T)
    xmask = torch.zeros(B, T, dtype=torch.bool)
    q = torch.zeros(B, Q)
    qmask = torch.zeros(B, Q, dtype=torch.bool)
    y = torch.full((B, Q), -1, dtype=torch.long)
    v50 = torch.full((B, Q), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        t, n = b["x"].shape[1], len(b["q"])
        x[i, :, :t] = torch.from_numpy(b["x"])
        xmask[i, :t] = True
        q[i, :n] = torch.from_numpy(b["q"])
        qmask[i, :n] = True
        y[i, :n] = torch.from_numpy(b["y"].astype(np.int64))
        v50[i, :n] = torch.from_numpy(b["v50"].astype(np.int64))
    subj = torch.tensor([int(b.get("subj", 0)) for b in batch], dtype=torch.long)   # subject id, 0 = main
    return dict(x=x, xmask=xmask, q=q, qmask=qmask, y=y, v50=v50, subj=subj)


# ----------------------------------------------------------------------------- holdout

def load_holdout(holdout_dir, subject=0):
    """Return list of examples in canonical submission order (sentences, then isolated words)."""
    os.makedirs(holdout_dir, exist_ok=True)
    files = {}
    for src, suffix in (("sentence", "holdout01_sentence"), ("word", "holdout2_word")):
        rel = f"COMPETITION_HOLDOUT/subj{subject:02d}_{suffix}.npz"
        dst = os.path.join(holdout_dir, os.path.basename(rel))
        if not os.path.exists(dst):
            _get(f"https://huggingface.co/datasets/{HOLDOUT_REPO}/resolve/main/{rel}", dst)
        files[src] = dst
    s = np.load(files["sentence"])
    meg, n_t, on, m = s["meg"], s["sentence_n_times"], s["word_onsets_s"], s["word_mask"]
    assert float(s["sfreq"]) == SFREQ
    valid = np.concatenate([meg[i, :, :n_t[i]] for i in range(len(n_t))], axis=1)
    med, sig = robust_scale_params(lambda a, b: valid[:, a:b], valid.shape[1], stride=1)
    exs = []
    for i in range(len(n_t)):
        x = np.clip((meg[i, :, :n_t[i]] - med[:, None]) / sig[:, None], -CLIP, CLIP).astype(np.float16)
        q = on[i, m[i]].astype(np.float32)
        exs.append(dict(x=x[:, :MAX_T].astype(np.float32), q=q, y=np.full(len(q), -1), v50=np.full(len(q), -1), subj=0))
    wd = np.load(files["word"])
    wm = wd["meg"]
    assert float(wd["sfreq"]) == SFREQ and float(wd["tmin"]) == 0.0
    flat = wm.transpose(1, 0, 2).reshape(N_CH, -1)
    med, sig = robust_scale_params(lambda a, b: flat[:, a:b], flat.shape[1], stride=1)
    for e in wm:
        x = np.clip((e - med[:, None]) / sig[:, None], -CLIP, CLIP).astype(np.float16).astype(np.float32)
        exs.append(dict(x=x, q=np.zeros(1, np.float32), y=np.full(1, -1), v50=np.full(1, -1), subj=0))   # holdout = main subject
    n_rows = int(m.sum()) + len(wm)
    return exs, n_rows
