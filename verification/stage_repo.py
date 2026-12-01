"""Stage the public GitHub repository and the release tarballs from the verification package.

repo/      = package without checkpoints/ (code, configs, README, NOTE, submission.csv, MANIFEST.sha256 refreshed)
release/   = checkpoints_{sentence,isolated,dascoli}.tar (each unpacks to checkpoints/<group>/...)
Usage: python verification/stage_repo.py
"""
import hashlib
import os
import shutil
import tarfile

ROOT = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(ROOT, "pkg_57267734")
REPO = os.path.join(ROOT, "repo_57267734")
REL = os.path.join(ROOT, "release_57267734")


def main():
    lines = []
    for dp, _, fs in sorted(os.walk(PKG)):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            if f != "MANIFEST.sha256":
                lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, PKG)}")
    open(os.path.join(PKG, "MANIFEST.sha256"), "w").write("\n".join(lines) + "\n")
    for d in (REPO, REL):
        if os.path.exists(d):
            shutil.rmtree(d)
    shutil.copytree(PKG, REPO, ignore=shutil.ignore_patterns("checkpoints", "__pycache__", "data"))
    shutil.copytree(os.path.join(PKG, "code/data"), os.path.join(REPO, "code/data"))
    os.makedirs(REL)
    for g in ("sentence", "isolated", "dascoli"):
        with tarfile.open(os.path.join(REL, f"checkpoints_{g}.tar"), "w") as t:
            t.add(os.path.join(PKG, "checkpoints", g), arcname=f"checkpoints/{g}")
    for f in sorted(os.listdir(REL)):
        print(f, os.path.getsize(os.path.join(REL, f)) // 2 ** 20, "MiB")
    print("repo files:", sum(len(fs) for _, _, fs in os.walk(REPO)))


if __name__ == "__main__":
    main()
