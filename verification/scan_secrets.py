"""Print every line in the package's text files that mentions a possible secret or personal identifier.
Usage: python verification/scan_secrets.py <dir>
"""
import os
import re
import sys

PAT = re.compile(r"gmail|rumo\.schilling|schilling|api[_-]?key|password|passwd|secret|KAGGLE_KEY|hf_[A-Za-z0-9]{20,}|"
                 r"gh[po]_[A-Za-z0-9]{20,}|token\s*=|Authorization|Bearer", re.I)
TEXT = (".py", ".md", ".json", ".sh", ".txt", ".diff", ".csv", ".sha256")


def main():
    root = sys.argv[1]
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            if not f.endswith(TEXT) or f in ("index.json", "submission.csv"):
                continue
            for i, line in enumerate(open(p, errors="replace"), 1):
                if PAT.search(line):
                    print(f"{os.path.relpath(p, root)}:{i}: {line.strip()[:160]}")


if __name__ == "__main__":
    main()
