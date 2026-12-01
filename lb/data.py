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
        self.gidx = np.nonzero(ok)[0]          # row in index.npz of each kept word (word indices here are renumbered)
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

def make_example(mm, t0, t1, onsets, labels, v50, max_t=MAX_T):
    """Cut [t0, t1) seconds (at most max_t samples); queries at onsets relative to t0."""
    a = int(round(t0 * SFREQ))
    b = min(int(round(t1 * SFREQ)), a + max_t)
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
      end   : the unit's LAST k ~ U{1..max_words} words (ends at the sentence end + its natural pause, like the
              holdout's last words)
      whole : the WHOLE unit, first word to last word + 1 s (no slicing; units longer than MAX_T are cut by the cap)
      long  : k ~ U{long_words} consecutive words from a random word of the unit, continuing ACROSS unit
              boundaries within the same session (multi-sentence crops; capped at MAX_T = 6 s)
    Crops end at the last word's offset + 1 s. Augmentation: crop start jitter U(+-jitter); per-word query
    jitter N(0, q_jitter); one common query shift U(+-q_shift) per crop (onsets vs MEG misalignment).

    I/O: with buffer_sessions > 0 (default) each worker holds that many WHOLE sessions in RAM (one
    sequential read each, the next one prefetched in a thread), samples a session with probability
    proportional to its number of train units and a unit uniformly within it, and replaces a session
    after it served crops_per_unit * n_units crops. Every unit is therefore drawn equally often overall.
    The channel-major fp16 memmaps make a random time crop 306 small reads, which stalls on a cold
    network disk once the data no longer fits in the page cache (full data: 47 GB vs 31 GB RAM)."""

    def __init__(self, index, max_words=9, mix=None, jitter=0.04, q_jitter=0.02, seed=0,
                 buffer_sessions=8, crops_per_unit=4.0, q_shift=0.0, long_words=(10, 20), max_crop_s=None,
                 splice_single=False):
        self.ix, self.max_words = index, max_words
        self.max_t = MAX_T if max_crop_s is None else int(max_crop_s * SFREQ)     # training crop length cap
        self.splice_single, self._sil = splice_single, {}      # isolated-word processing of single-word crops
        self.q_shift, self.long_words = q_shift, long_words
        self.buffer_sessions, self.crops_per_unit = buffer_sessions, crops_per_unit
        mix = mix or dict(single=0.2, start=0.5, mid=0.3)
        tot = sum(mix.values())
        self.p = np.array([mix.get("single", 0), mix.get("start", 0), mix.get("mid", 0), mix.get("long", 0),
                           mix.get("end", 0), mix.get("whole", 0)], dtype=np.float64) / tot
        self.jitter, self.q_jitter, self.seed = jitter, q_jitter, seed
        self.units = np.nonzero(index.unit_split == 0)[0]
        if getattr(index, "train_sess_allowed", None) is not None:      # cfg train_sessions (probe)
            self.units = self.units[np.isin(index.unit_sess[self.units], index.train_sess_allowed)]

    # broad_weight (set by train.run from cfg): None -> uniform over all train units (identical to the subject-
    # free sampler; broad share = broad unit share); else a crop comes from a broad-subject unit with this prob.
    broad_weight = None
    use_ph = False          # set by train.run when cfg phoneme_aux > 0 (needs index.ph = PhonemeTable)
    use_emb = False         # set by train.run when cfg emb_aux > 0: ex["emb_idx"] = index.npz row of each query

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
        t_ = 0 if getattr(self, "deterministic", False) else int(time.time())   # deterministic: fixed crop sequence
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919 + t_)
        if self.buffer_sessions:
            yield from self._iter_buffered(rng)
            return
        cache = {}
        while True:
            u = self._unit(rng)
            sess = self.ix.unit_sess[u]
            if sess not in cache:
                if len(cache) > 64:
                    cache.clear()
                cache[sess] = self.ix.memmap(sess)
            ex = self._crop(rng, u, cache[sess])
            if ex is not None:
                yield ex

    def _iter_buffered(self, rng):
        sess_of = self.ix.unit_sess[self.units]
        by_sess = {}
        for u, s_ in zip(self.units, sess_of):
            by_sess.setdefault(int(s_), []).append(u)
        by_sess = {k: np.array(v) for k, v in by_sess.items()}
        subj = self.ix.sess_subj
        groups = [[s_ for s_ in by_sess if subj[s_] == 0], [s_ for s_ in by_sess if subj[s_] != 0]]
        n_units = [sum(len(by_sess[s_]) for s_ in g) for g in groups]
        if self.broad_weight is None or not groups[1]:
            p_grp = np.array(n_units, dtype=np.float64) / sum(n_units)
        else:
            p_grp = np.array([1.0 - self.broad_weight, self.broad_weight])
        cap = [self.buffer_sessions, max(1, self.buffer_sessions // 2)]
        queues = [list(rng.permutation(g)) if g else [] for g in groups]
        qpos = [0, 0]
        pool = cf.ThreadPoolExecutor(1)

        def next_sess(g):
            s_ = queues[g][qpos[g] % len(queues[g])]
            qpos[g] += 1
            return s_

        def load(s_):
            return s_, np.ascontiguousarray(self.ix.memmap(s_))   # one sequential read of the whole session

        buf = [dict(), dict()]
        pending = [None, None]
        for g in (0, 1):
            if not groups[g] or p_grp[g] == 0:
                continue
            for _ in range(min(cap[g], len(groups[g]))):
                s_, arr = load(next_sess(g))
                buf[g][s_] = [arr, by_sess[s_], self.crops_per_unit * len(by_sess[s_])]
            if len(groups[g]) > cap[g]:
                pending[g] = pool.submit(load, next_sess(g))
        while True:
            g = int(rng.choice(2, p=p_grp))
            keys = list(buf[g])
            wts = np.array([len(buf[g][k][1]) for k in keys], dtype=np.float64)
            s_ = keys[int(rng.choice(len(keys), p=wts / wts.sum()))]
            ent = buf[g][s_]
            u = ent[1][rng.integers(len(ent[1]))]
            ex = self._crop(rng, u, ent[0])
            ent[2] -= 1
            if ent[2] <= 0 and pending[g] is not None:      # rotate: evict, swap in the prefetched session
                del buf[g][s_]
                ns, arr = pending[g].result()
                if ns in buf[g]:
                    buf[g][ns][2] += self.crops_per_unit * len(by_sess[ns])
                else:
                    buf[g][ns] = [arr, by_sess[ns], self.crops_per_unit * len(by_sess[ns])]
                pending[g] = pool.submit(load, next_sess(g))
            elif ent[2] <= 0:
                ent[2] = self.crops_per_unit * len(ent[1])  # everything fits in the buffer: just refill
            if ex is not None:
                yield ex

    def _splice(self, rng, ex, sess, i, t0, data):
        """Isolated-word processing: from the NEXT word's onset on, replace the window with MEG from real pauses
        (>= 0.8 s silence) of the same session -> no next-word response and no zero edge (no duration leak)."""
        w = self.ix.w
        if i + 1 >= len(w["onset"]) or w["sess"][i + 1] != sess:
            return
        c = int(round((w["onset"][i + 1] - t0) * SFREQ))
        T = ex["x"].shape[1]
        if c <= 0 or c >= T:
            return
        if sess not in self._sil:
            r = np.nonzero(w["sess"] == sess)[0]
            on, off = w["onset"][r], w["onset"][r] + w["dur"][r]
            g0, g1 = off[:-1] + 0.15, on[1:] - 0.05
            ok = g1 - g0 >= 0.8
            self._sil[sess] = np.stack([g0[ok], g1[ok]], 1)
        pool = self._sil[sess]
        if not len(pool):
            return
        need, fill = T - c, []
        while need > 0:
            a, b = pool[rng.integers(len(pool))]
            n = int((b - a) * SFREQ)
            L = min(need, n)
            s0 = int(round(a * SFREQ)) + int(rng.integers(0, max(1, n - L + 1)))
            fill.append(np.asarray(data[:, s0:s0 + L], dtype=np.float32))
            need -= L
        ex["x"][:, c:] = np.concatenate(fill, 1)[:, :T - c]

    def _crop(self, rng, u, data):
        """One training example from unit u, cut from `data` (memmap or in-RAM array of its session)."""
        w = self.ix.w
        if True:
            st, ln, sess = self.ix.unit_start[u], self.ix.unit_len[u], self.ix.unit_sess[u]
            mode = rng.choice(6, p=self.p)
            if mode == 0:                                   # single word
                k = 1
                i0 = st + int(rng.integers(0, ln))
            elif mode == 1:                                 # sentence start
                k = ln if ln <= self.max_words else int(rng.integers(1, self.max_words + 1))
                i0 = st
            elif mode == 2:                                 # mid-sentence run
                k = min(int(rng.integers(1, self.max_words + 1)), ln)
                i0 = st + int(rng.integers(0, ln - k + 1))
            elif mode == 5:                                 # whole unit, no slicing
                k, i0 = ln, st
            elif mode == 4:                                 # sentence end: the unit's last k words
                k = min(int(rng.integers(1, self.max_words + 1)), ln)
                i0 = st + ln - k
            else:                                           # long multi-sentence crop (same session)
                i0 = st + int(rng.integers(0, ln))
                k = min(int(rng.integers(self.long_words[0], self.long_words[1] + 1)), len(w["onset"]) - i0)
                same = np.nonzero(w["sess"][i0:i0 + k] != sess)[0]
                if len(same):
                    k = int(same[0])
            sl = slice(i0, i0 + k)
            on, du = w["onset"][sl], w["dur"][sl]
            t0 = on[0] + rng.uniform(-self.jitter, self.jitter)
            t1 = t0 + 1.0 if mode == 0 else on[-1] + du[-1] + TAIL
            if t0 < 0 or self.ix.in_zone(sess, t0, t1) or t1 * SFREQ >= self.ix.n_samples[sess]:
                return None
            qj = on + rng.normal(0, self.q_jitter, size=k) + (rng.uniform(-self.q_shift, self.q_shift) if self.q_shift else 0.0)
            ex = make_example(data, t0, t1, qj, w["label"][sl], w["v50"][sl], max_t=self.max_t)
            if len(ex["q"]) == 0:
                return None
            if mode == 0 and self.splice_single:
                self._splice(rng, ex, int(sess), i0, t0, data)
            ex["subj"] = int(self.ix.sess_subj[sess])
            if self.use_ph:                                  # frame labels for the phoneme auxiliary loss
                a = int(round(t0 * SFREQ))
                ex["ph"] = self.ix.ph.frames(int(sess), a, a + ex["x"].shape[1])
            if self.use_emb:                                 # rows of the contextual-embedding table
                a = int(round(t0 * SFREQ))
                b_ = min(int(round(t1 * SFREQ)), a + self.max_t)
                q_rel = np.asarray(qj, dtype=np.float32) - np.float32(a / SFREQ)
                kept = q_rel < (b_ - a) / SFREQ - 0.05
                ex["emb_idx"] = self.ix.gidx[sl][kept]
                assert len(ex["emb_idx"]) == len(ex["q"])
            return ex


def eval_units(index, split, mode, max_words=8, max_units=None, seed=0, max_sessions=None):
    """Deterministic eval examples. mode='sentence': each unit chunked into runs of <= max_words words,
    crop [first onset, last offset + 1 s]. mode='sentstart': only the first <= 9 words of each unit
    (sentence start after silence, like the holdout). mode='word': every vocab50 word, 1 s window."""
    w = index.w
    rng = np.random.default_rng(seed)
    units = np.nonzero((index.unit_split == split) & index.eval_ok)[0]
    if split == 0 and getattr(index, "train_sess_allowed", None) is not None:
        units = units[np.isin(index.unit_sess[units], index.train_sess_allowed)]
    if max_sessions is not None:                     # cheap preload: draw units from a few sessions only
        ss = np.unique(index.unit_sess[units])
        keep = rng.choice(ss, min(max_sessions, len(ss)), replace=False)
        units = units[np.isin(index.unit_sess[units], keep)]
    if max_units is not None and len(units) > max_units:
        units = np.sort(rng.choice(units, max_units, replace=False))
    out = []
    for u in units:
        st, ln, sess = index.unit_start[u], index.unit_len[u], index.unit_sess[u]
        if mode == "sentstart":
            sl = slice(st, st + min(ln, 9))
            out.append((sess, w["onset"][sl][0], w["onset"][sl][-1] + w["dur"][sl][-1] + TAIL, sl))
        elif mode == "sentence":
            for c in range(st, st + ln, max_words):
                sl = slice(c, min(c + max_words, st + ln))
                out.append((sess, w["onset"][sl][0], w["onset"][sl][-1] + w["dur"][sl][-1] + TAIL, sl))
        else:
            for i in range(st, st + ln):
                if w["v50"][i] >= 0:
                    out.append((sess, w["onset"][i], w["onset"][i] + 1.0, slice(i, i + 1)))
    return out


class EvalSet(torch.utils.data.Dataset):
    """Eval examples, materialised once in RAM (fp16). Sessions with many items are read whole and
    sequentially (see TrainCrops on why random memmap crops are slow on Kaggle); others per item."""

    def __init__(self, index, items, preload=True, whole_session_min_items=40):
        self.ix, self.items, self.cache = index, items, {}
        self.data = None
        if preload:
            w = index.w
            self.data = [None] * len(items)
            by = {}
            for i, it in enumerate(items):
                by.setdefault(int(it[0]), []).append(i)
            for sess, idx in by.items():
                mm = index.memmap(sess)
                src = np.ascontiguousarray(mm) if len(idx) >= whole_session_min_items else mm
                for i in idx:
                    _, t0, t1, sl = items[i]
                    ex = make_example(src, t0, t1, w["onset"][sl], w["label"][sl], w["v50"][sl])
                    ex["x"] = ex["x"].astype(np.float16)
                    ex["subj"] = int(index.sess_subj[sess])
                    self.data[i] = ex
                del src, mm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.data is not None:
            ex = dict(self.data[i])
            ex["x"] = ex["x"].astype(np.float32)
            return ex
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
    out = dict(x=x, xmask=xmask, q=q, qmask=qmask, y=y, v50=v50, subj=subj)
    if "emb_idx" in batch[0]:
        ei = torch.full((B, Q), -1, dtype=torch.long)
        for i, b in enumerate(batch):
            ei[i, :len(b["emb_idx"])] = torch.from_numpy(b["emb_idx"].astype(np.int64))
        out["emb_idx"] = ei
    if "ph" in batch[0]:
        ph = torch.full((B, T), -1, dtype=torch.long)
        for i, b in enumerate(batch):
            ph[i, :len(b["ph"])] = torch.from_numpy(b["ph"].astype(np.int64))
        out["ph"] = ph
    return out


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
        assert q.max() < x.shape[1] / SFREQ - 0.05, f"holdout sentence {i}: query beyond recording"
        exs.append(dict(x=x.astype(np.float32), q=q, y=np.full(len(q), -1), v50=np.full(len(q), -1), subj=0))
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
