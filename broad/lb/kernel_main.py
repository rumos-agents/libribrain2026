"""Entry point (Kaggle kernel or local): fetch events -> index -> fetch/convert MEG -> train -> holdout CSV.

Usage: python -m lb.kernel_main config.json
Config keys: see kaggle bundles; paths default to Kaggle locations.
"""
import json
import os
import platform
import sys
import time

import numpy as np
import torch

from . import broad, build_index
from .data import Index, fetch_events, prepare_sessions
from .train import predict_holdout, run


def select_sessions(sessions, cfg):
    sel = cfg.get("sessions", "all")
    if isinstance(sel, list):
        return [s for s in sessions if s["sid"] in sel]
    out = []
    n_sher = 0
    for s in sessions:
        if s["part"] == "test" and not cfg.get("include_test", False):
            continue
        if sel == "all" or s["part"] == "val" or s["task"] in ("TIMIT", "MOCHATIMIT"):
            out.append(s)
        elif s["task"].startswith("Sherlock") or s["task"] == "TheMoth":
            if n_sher < cfg.get("max_train_sessions", 10**9):
                out.append(s)
                n_sher += 1
    return out


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    work = cfg.get("work_dir", "/kaggle/temp_lb")
    out_dir = cfg.get("out_dir", "/kaggle/working")
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = dict(python=platform.python_version(), torch=torch.__version__, device=str(dev),
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
               n_gpu=torch.cuda.device_count(), cpus=os.cpu_count())
    if dev.type == "cuda":
        a = torch.randn(1024, 1024, device=dev)
        (a @ a).sum().item()
        torch.cuda.synchronize()
    elif cfg.get("require_gpu", True):
        raise SystemExit("REQUIRE_GPU: no CUDA device")
    log(f"env {env}")
    json.dump(dict(env=env, cfg=cfg), open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)

    all_sessions = json.load(open(cfg["sessions_file"]))
    events_dir = os.path.join(work, "events")
    broad_subjects = broad.subjects_from_cfg(cfg)            # None unless cfg broad=true
    fetch_events(all_sessions + broad.broad_sessions(broad_subjects), events_dir)
    index_dir = os.path.join(work, "index")
    build_index.build(events_dir, index_dir, broad_subjects=broad_subjects)
    meta = json.load(open(os.path.join(index_dir, "index.json")))
    main_sessions = [s for s in meta["sessions"] if s.get("subject", "0") == "0"]
    sel = select_sessions(main_sessions, cfg) + broad.select_broad(meta["sessions"], cfg)
    log(f"sessions selected {len(sel)} of {len(meta['sessions'])}; events+index in {time.time()-t0:.0f}s")
    n_samples = prepare_sessions(sel, os.path.join(work, "h5"), os.path.join(work, "mm"),
                                 threads=cfg.get("dl_threads", 6), log=log)
    log(f"data ready: {len(n_samples)} sessions, {sum(n_samples.values())/250/3600:.1f} h, t={time.time()-t0:.0f}s")
    index = Index(index_dir, n_samples, os.path.join(work, "mm"))
    log(f"index: {len(index.w['onset'])} usable words, train units {(index.unit_split == 0).sum()}, "
        f"val units {(index.unit_split == 1).sum()}")
    if broad_subjects is not None:
        broad.summary(index, log=log)
        n_val = int((index.unit_split == 1).sum())
        log(f"broad eval filter: sub-0 texts also heard by loaded broad sessions {index.eval_excluded} excluded from "
            f"val/test; val units remaining {int(((index.unit_split == 1) & index.eval_ok).sum())} of {n_val}, "
            f"test units remaining {int(((index.unit_split == 2) & index.eval_ok).sum())} of "
            f"{int((index.unit_split == 2).sum())}")
    runs = cfg.get("runs") or [dict(name=".")]
    for r in runs:
        rc = {**{k: v for k, v in cfg.items() if k != "runs"}, **r}
        rdir = os.path.join(out_dir, r["name"])
        log(f"=== RUN {r['name']}: {json.dumps(r)}")
        try:
            model, best = run(rc, index, rdir, dev, log=log)
            if rc.get("predict_holdout", True):
                predict_holdout(model, index, rc, os.path.join(work, "holdout"), rdir, dev, log=log)
            log(f"RUN_OK {r['name']} best {best:.4f} t={time.time()-t0:.0f}s")
        except Exception as e:  # noqa: BLE001 - one failed arm must not kill the others
            import traceback
            log(f"RUN_FAILED {r['name']}: {e!r}\n{traceback.format_exc()}")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    log(f"ALL_DONE total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
