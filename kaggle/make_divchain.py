"""Write the two server configs + launcher for the disagreement-trained curriculum chain (portfolio study).

Each new model k (seed 30+k, k = 1..10): phase 1 (single spliced words) and phase 2 (ph + dur + emb aux, from its own
phase 1) are trained with loss CE + 0.55 * corr(own logits, mean of all previous models' cached logits) on a FIXED crop
sequence (crop_seed); after each model its predictions on the sequence are added to the cache (exact crop cache).
Seed 21 (and its phase 1) seed both caches. Writes configs/server_divc1.json, configs/server_divc2.json, run_divchain.sh
into OUTDIR (default: kaggle/divchain), to be copied to the server. Usage: python kaggle/make_divchain.py
"""
import json
import os

R = "/home/agent/libribrain2026/"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "divchain")
LAM, SEEDS = 0.55, list(range(31, 41))   # lambda* for the soft top-10 term (c2 2.062, c1 0.303)
DIV = dict(div_kind="top10", div_temp=0.5)   # soft top-10 overlap; hinge target below
TARGET = 0.604                                # A* for d* = 0.30 (d = 1.546 - 2.062 A)
P1_CACHE, P2_CACHE = R + "runs/divc/p1_cache", R + "runs/divc/p2_cache"


def main():
    os.makedirs(OUT, exist_ok=True)
    srv = os.path.join(HERE, "divchain_base")       # base configs fetched from the server (server_curr1b/2b.json)
    p1 = json.load(open(os.path.join(srv, "server_curr1b.json")))
    p2 = json.load(open(os.path.join(srv, "server_curr2b.json")))
    b1 = dict({k: v for k, v in p1["runs"][0].items() if k not in ("name", "seed")}, **DIV)
    b2 = dict({k: v for k, v in p2["runs"][0].items() if k not in ("name", "seed", "init_ckpt")}, **DIV)
    s1, s2 = int(p1["steps"]) + 10, int(p2["steps"]) + 10
    c1 = dict(p1, out_dir=R + "runs/divc1", crop_seed=4242, runs=[
        dict(b1, name="p1_cache_init", predict_holdout=False,
             div_cache_build=dict(ckpts=[R + "runs/curr1b/curr_iso_s21/last.pt"], out=P1_CACHE, steps=s1))])
    c2 = dict(p2, out_dir=R + "runs/divc2", crop_seed=4343, runs=[
        dict(b2, name="p2_cache_init", predict_holdout=False,
             div_cache_build=dict(ckpts=[R + "runs/curr2b/curr_ph_dur_emb_s21/best.pt"], out=P2_CACHE, steps=s2))])
    for s in SEEDS:
        c1["runs"] += [dict(b1, name=f"p1_s{s}", seed=s, div_lambda=LAM, div_target=TARGET, div_cache=P1_CACHE, predict_holdout=False),
                       dict(b1, name=f"p1cache_s{s}", predict_holdout=False,
                            div_cache_build=dict(ckpts=[R + f"runs/divc1/p1_s{s}/last.pt"], out=P1_CACHE, steps=s1))]
        c2["runs"] += [dict(b2, name=f"p2_s{s}", seed=s, div_lambda=LAM, div_target=TARGET, div_cache=P2_CACHE,
                            init_ckpt=R + f"runs/divc1/p1_s{s}/last.pt"),
                       dict(b2, name=f"p2cache_s{s}", predict_holdout=False,
                            div_cache_build=dict(ckpts=[R + f"runs/divc2/p2_s{s}/best.pt"], out=P2_CACHE, steps=s2))]
    json.dump(c1, open(os.path.join(OUT, "server_divc1.json"), "w"), indent=1)
    json.dump(c2, open(os.path.join(OUT, "server_divc2.json"), "w"), indent=1)
    sh = f"""#!/bin/bash
# Disagreement-trained curriculum chain (LibriBrain portfolio study), then resume the paused tichubot MMD run.
cd {R}
mkdir -p runs/divc runs/divc1 runs/divc2
PY=$HOME/envs/libribrain/bin/python
echo "$(date -u) start phase-1 chain" >> runs/divc/chain.log
$HOME/llm/gpu-run --name libribrain-divchain --mib 8000 -- $PY -m lb.kernel_main configs/server_divc1.json > runs/divc1/stdout.txt 2>&1
echo "$(date -u) phase-1 chain exit $?" >> runs/divc/chain.log
$HOME/llm/gpu-run --name libribrain-divchain --mib 8000 -- $PY -m lb.kernel_main configs/server_divc2.json > runs/divc2/stdout.txt 2>&1
echo "$(date -u) phase-2 chain exit $?" >> runs/divc/chain.log
echo "DIVCHAIN_DONE $(date -u)" >> runs/divc/chain.log
cd $HOME/mmd_runs && setsid nohup ./launch.sh > launch_resume.log 2>&1 < /dev/null &
echo "$(date -u) tichubot MMD resume launched" >> {R}runs/divc/chain.log
"""
    open(os.path.join(OUT, "run_divchain.sh"), "w").write(sh)
    print(f"phase 1: {len(c1['runs'])} runs, cache steps {s1}; phase 2: {len(c2['runs'])} runs, cache steps {s2}")


if __name__ == "__main__":
    main()
