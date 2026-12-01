"""Broad subjects (pnpl/LibriBrain2 Sherlock1/derivatives, sub-1..32) as extra TRAINING data.

Every broad subject heard Sherlock1 ses-11 and ses-12, i.e. the same text as sub-0's validation
(ses-11) and test (ses-12) sessions. Hence:
  - broad sessions are always partition "train" (split 0), never val/test, and carry no zones;
  - they are appended after all sub-0 sessions/units in the index, so sub-0 session ids, unit ids,
    splits, zones, vocabulary and train_counts are unchanged (vocab is counted on sub-0 words only);
  - whenever a broad session is loaded (n_samples > 0), the sub-0 units of the same (task, ses) are
    removed from every evaluation set (eval filter, `eval_unit_mask`); only sub-0 units are evaluated.
Recordings:
  sub-1..12   serialised/                full sessions (~24 min)
  sub-13..22  serialised_competition/    desc-firsthalf    (~12 min per session)
  sub-23..32  serialised_competition/    desc-firstquarter (~6 min per session)
Words whose window does not fit inside the (truncated) recording are dropped by Index.
Config keys: broad (bool, default false), broad_subjects (list of ints, default 1..32 except sub-29, see SUSPECT),
broad_weight (fraction of training crops from broad sessions; default None = proportional to units),
subject_embed ("none" | "binary" | "per_subject", see model.py).
"""
import glob
import os
import re

import numpy as np

from .common import session_id

TASK, SESSIONS, RUN = "Sherlock1", ("11", "12"), "1"
ALL_SUBJECTS = tuple(range(1, 33))
# sub-29: its event times interleave sentences (time-sorted words form ~700 sentence blocks for ~200 sentences;
# all other subjects: one block per sentence) -> labels unreliable; used only when listed in broad_subjects.
SUSPECT = (29,)
DEFAULT_SUBJECTS = tuple(s for s in ALL_SUBJECTS if s not in SUSPECT)
N_SUBJECT_IDS = 33                   # 0 = main subject, 1..32 broad


def subjects_from_cfg(cfg):
    """None when broad data is off, else the list of broad subject numbers."""
    if not cfg.get("broad", False):
        return None
    subs = cfg.get("broad_subjects") or DEFAULT_SUBJECTS
    subs = sorted({int(s) for s in subs})
    assert all(1 <= s <= 32 for s in subs), subs
    return subs


def broad_sessions(subjects):
    """Session dicts (same keys as sessions.json + subject) for the given broad subjects."""
    return [dict(task=TASK, ses=ses, run=RUN, subject=str(n)) for n in subjects or () for ses in SESSIONS]


def event_paths(events_dir, subjects):
    """Event TSVs of the broad subjects present in events_dir, ordered by subject number then session."""
    out = []
    for n in subjects or ():
        for ses in SESSIONS:
            out += sorted(glob.glob(os.path.join(events_dir, f"sub-{n}_ses-{ses}_task-{TASK}_run-*_events.tsv")))
    return out


def subject_of_events(path):
    return str(int(re.match(r"sub-(\d+)_", os.path.basename(path)).group(1)))


def select_broad(sessions, cfg):
    """Broad sessions (from index.json) to download/train on. A list-valued cfg['sessions'] restricts
    them to the sids named there; otherwise all broad sessions in the index are used."""
    if subjects_from_cfg(cfg) is None:
        return []
    br = [s for s in sessions if s.get("subject", "0") != "0"]
    sel = cfg.get("sessions", "all")
    if isinstance(sel, list):
        br = [s for s in br if s["sid"] in sel]
    return br


def session_subjects(sessions):
    return np.array([int(s.get("subject", "0")) for s in sessions], dtype=np.int64)


def eval_unit_mask(index):
    """Units allowed in evaluation sets: main subject only, minus sub-0 units whose (task, ses) text is
    also heard in a LOADED broad session (those words are in training)."""
    subj = index.sess_subj
    loaded = index.n_samples > 0
    leaked = {(s["task"], s["ses"]) for i, s in enumerate(index.sessions) if subj[i] != 0 and loaded[i]}
    sess_ok = np.array([subj[i] == 0 and (s["task"], s["ses"]) not in leaked
                        for i, s in enumerate(index.sessions)], dtype=bool)
    return sess_ok[index.unit_sess] if len(index.unit_sess) else np.zeros(0, bool), sorted(leaked)


def summary(index, log=print):
    """Hours and words per broad subject among the loaded sessions."""
    subj = index.sess_subj
    ws = index.w["sess"]
    rows = []
    for n in sorted(set(subj[(subj != 0) & (index.n_samples > 0)].tolist())):
        si = np.nonzero((subj == n) & (index.n_samples > 0))[0]
        rows.append((n, len(si), index.n_samples[si].sum() / 250 / 3600, int(np.isin(ws, si).sum())))
    if rows:
        tot_h = sum(r[2] for r in rows)
        tot_w = sum(r[3] for r in rows)
        tr = index.unit_split == 0
        share = float((subj[index.unit_sess[tr]] != 0).mean()) if tr.any() else 0.0
        log(f"broad: {len(rows)} subjects, {sum(r[1] for r in rows)} sessions, {tot_h:.2f} h, {tot_w} words; "
            f"{share:.1%} of train units (= crop share when broad_weight is None)")
        for g, lo, hi in (("sub-1..12", 1, 12), ("sub-13..22", 13, 22), ("sub-23..32", 23, 32)):
            rr = [r for r in rows if lo <= r[0] <= hi]
            if rr:
                log(f"  {g}: {len(rr)} subjects, {sum(r[2] for r in rr):.2f} h, {sum(r[3] for r in rr)} words "
                    f"(per subject {np.mean([r[2] for r in rr]):.2f} h, {np.mean([r[3] for r in rr]):.0f} words)")
    return rows
