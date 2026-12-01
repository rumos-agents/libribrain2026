"""One-shot status for every registered Kaggle run: query status, fetch outputs of finished runs that
have not been fetched yet, print a compact table. Safe to run on every wake-up.

Registry: kaggle/runs.json  [{"slug": ..., "dest": ..., "pushed": ..., "purpose": ..., "fetched": bool}]
Prints the current time first and flags every unfinished run past its expected finish as OVERDUE
(failsafe: a wrong command / dead poller / stuck kernel shows up as OVERDUE on the next wake-up).
Usage:  python kaggle/status.py                 (check + fetch)
        python kaggle/status.py add <slug> <dest> "<purpose>" <expected_minutes>
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(ROOT, "kaggle", "runs.json")
KAGGLE = "/home/rumo/Work/python/rl_env/bin/kaggle"


def load():
    return json.load(open(REG)) if os.path.exists(REG) else []


def save(reg):
    json.dump(reg, open(REG, "w"), indent=1)


def status(slug):
    try:
        out = subprocess.run([KAGGLE, "kernels", "status", slug], capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"
    line = [l for l in out.splitlines() if "status" in l]
    return line[-1].split("KernelWorkerStatus.")[-1].strip('" ') if line else out.strip()[-80:]


def live_tail(slug, seconds=20):
    """Last progress line from the running kernel's live log (kaggle kernels logs -f, cut after N s)."""
    try:
        out = subprocess.run(["timeout", str(seconds), KAGGLE, "kernels", "logs", "-f", slug],
                             capture_output=True, text=True).stdout
    except Exception as e:  # noqa: BLE001
        return f"live log error {e}"
    keys = ("prepared", "data ready", "step ", "EVAL", "RUN_", "FAIL", "Error", "Traceback")
    lines = [l for l in out.splitlines() if any(k in l for k in keys)]
    return ("LIVE " + lines[-1].strip()[:150]) if lines else "LIVE (no progress line yet)"


def main():
    reg = load()
    if len(sys.argv) > 1 and sys.argv[1] == "add":
        mins = float(sys.argv[5]) if len(sys.argv) > 5 else 120
        reg.append(dict(slug=sys.argv[2], dest=sys.argv[3], purpose=sys.argv[4] if len(sys.argv) > 4 else "",
                        pushed=time.strftime("%Y-%m-%d %H:%M"),
                        expect_by=time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + mins * 60)),
                        fetched=False))
        save(reg)
        print(f"registered {sys.argv[2]}")
        return
    now = time.strftime("%Y-%m-%d %H:%M")
    print(f"NOW {now}")
    for r in reg:
        if r.get("fetched"):
            st = "FETCHED"
        else:
            st = status(r["slug"])
            if st in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
                os.makedirs(r["dest"], exist_ok=True)
                subprocess.run([KAGGLE, "kernels", "output", r["slug"], "-p", r["dest"], "--force"],
                               capture_output=True, text=True, timeout=1800)
                r["fetched"], r["final_status"] = True, st
                save(reg)
                st = f"{st} -> fetched"
        log = os.path.join(r["dest"], "log.txt")
        tail = ""
        if os.path.exists(log):
            done = [l.strip() for l in open(log) if "RUN_OK" in l or "RUN_FAILED" in l or "ALL_DONE" in l]
            tail = " | ".join(x[11:90] for x in done[-3:])
        if st == "RUNNING":
            tail = live_tail(r["slug"])
        if not r.get("fetched") and r.get("expect_by") and now > r["expect_by"]:
            st = f"OVERDUE({st})"
        print(f"{r['slug']:32s} {r['pushed']} exp {r.get('expect_by', '?')[11:]}  {st:22s} {r.get('purpose', '')[:40]:40s} {tail}")


if __name__ == "__main__":
    main()
