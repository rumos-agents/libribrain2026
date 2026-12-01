"""Disagreement chain 3 (server): seeds 41-50, curriculum recipe of seed 21, both phases, each model trained with
loss CE + LAM * corr(soft true-word top-10 hit, mean hit of all previous models) on the fixed crop sequence (exact cache).
rho (score correlation) = class-weighted hit correlation was verified on val (r .967 over 91 pairs), so the closed form's
variable is used directly; LAM from the closed form at (Delta .02, rho .70, sigma .05). No hinge, no calibration.
Writes configs/server_divd{1,2}.json. Usage (server): python kaggle/make_divchain2.py
"""
import json
import os

import numpy as np

R = "/home/agent/libribrain2026/"
_UNUSED_D_VAL_S21 = {"s22": .226, "s23": .233, "s24": .229, "c31": .492, "c32": .473, "c33": .429, "c34": .389, "c35": .394,
             "c36": .409, "c37": .370, "c38": .398, "c39": .392, "c40": .368}
LAM = 0.25   # = (dG/drho / dG/dDelta) at (Delta .02, rho .70, sigma .05) / C1 (0.303): 0.074 acc per rho / 0.303
SEEDS = list(range(41, 51))


def main():
    """chain 3: hit-correlation term (closed-form variable rho), linear, lambda 0.25; no calibration, no hinge"""
    base1 = json.load(open(R + "configs/server_divc1.json"))
    base2 = json.load(open(R + "configs/server_divc2.json"))
    kind = dict(div_kind="hitcorr", div_temp=0.5)
    div = dict(kind, div_lambda=LAM)
    c1, c2 = dict(base1, out_dir=R + "runs/divd1"), dict(base2, out_dir=R + "runs/divd2")
    p1c, p2c = R + "runs/divd/p1_cache", R + "runs/divd/p2_cache"
    tmpl1 = {k: v for k, v in base1["runs"][1].items() if not k.startswith("div") and k not in ("name", "seed")}
    tmpl2 = {k: v for k, v in base2["runs"][1].items() if not k.startswith("div") and k not in ("name", "seed", "init_ckpt")}
    s1, s2 = base1["runs"][0]["div_cache_build"]["steps"], base2["runs"][0]["div_cache_build"]["steps"]
    c1["runs"] = [dict(tmpl1, **kind, name="p1_cache_init", predict_holdout=False,
                       div_cache_build=dict(ckpts=[R + "runs/curr1b/curr_iso_s21/last.pt"], out=p1c, steps=s1))]
    c2["runs"] = [dict(tmpl2, **kind, name="p2_cache_init", predict_holdout=False,
                       div_cache_build=dict(ckpts=[R + "runs/curr2b/curr_ph_dur_emb_s21/best.pt"], out=p2c, steps=s2))]
    for s in SEEDS:
        c1["runs"] += [dict(tmpl1, **div, name=f"p1_s{s}", seed=s, div_cache=p1c, predict_holdout=False),
                       dict(tmpl1, **kind, name=f"p1cache_s{s}", predict_holdout=False,
                            div_cache_build=dict(ckpts=[R + f"runs/divd1/p1_s{s}/last.pt"], out=p1c, steps=s1))]
        c2["runs"] += [dict(tmpl2, **div, name=f"p2_s{s}", seed=s, div_cache=p2c, init_ckpt=R + f"runs/divd1/p1_s{s}/last.pt"),
                       dict(tmpl2, **kind, name=f"p2cache_s{s}", predict_holdout=False,
                            div_cache_build=dict(ckpts=[R + f"runs/divd2/p2_s{s}/best.pt"], out=p2c, steps=s2))]
    json.dump(c1, open(R + "configs/server_divd1.json", "w"), indent=1)
    json.dump(c2, open(R + "configs/server_divd2.json", "w"), indent=1)
    print(f"configs written: server_divd1.json, server_divd2.json (hitcorr, lambda {LAM})")


if __name__ == "__main__":
    main()
