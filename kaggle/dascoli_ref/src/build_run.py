"""Build ../run.py: embed the (patched) dascoli-word-decoding code as a base64 zip.

Usage: python build_run.py <repo_clone>
The clone must already have patches/apply_patches.py applied (this script checks).
"""
import ast
import base64
import io
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKAGES = [  # (source dir in repo, dest dir in zip)
    ("sentence_decoding", "sentence_decoding"),
    ("neuralset/neuralset", "neuralset/neuralset"),
    ("neuraltrain/neuraltrain", "neuraltrain/neuraltrain"),
]


def keep(p: Path) -> bool:
    if "__pycache__" in p.parts or p.suffix == ".pyc":
        return False
    if p.name.startswith("test_") or p.name == "conftest.py":
        return False
    return p.is_file()


def main(repo):
    repo = Path(repo).resolve()
    src_main = (repo / "sentence_decoding/main.py").read_text()
    assert "PATCH: lazy import" in src_main, "apply patches/apply_patches.py first"
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "-C", str(repo), "diff"], capture_output=True, text=True).stdout
    (ROOT / "patches" / "repo_patches.diff").write_text(diff)

    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, dst in PACKAGES:
            for p in sorted((repo / src).rglob("*")):
                if keep(p):
                    zf.write(p, f"{dst}/{p.relative_to(repo / src)}")
                    n += 1
        zf.write(repo / "LICENSE", "LICENSE")
        zf.writestr("SOURCE.txt", f"https://github.com/neural-processing-lab/dascoli-word-decoding @ {commit}\n")
        zf.writestr("PATCHES.diff", diff)
    b64 = base64.b64encode(buf.getvalue()).decode()
    tmpl = (HERE / "run_template.py").read_text()
    assert tmpl.count("@@CODE_ZIP_B64@@") == 1
    out = tmpl.replace("@@CODE_ZIP_B64@@", b64)
    ast.parse(out)
    (ROOT / "run.py").write_text(out)
    print(f"wrote {ROOT / 'run.py'}: {n} files, zip {len(buf.getvalue()) / 1e3:.0f} kB, "
          f"run.py {len(out) / 1e3:.0f} kB, repo commit {commit}")


if __name__ == "__main__":
    main(sys.argv[1])
