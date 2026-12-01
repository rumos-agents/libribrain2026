"""Sum the sizes of the serialised (h5) preprocessed files for sub-0 per corpus on Hugging Face."""
import json
import re
import urllib.request
from collections import defaultdict

REPOS = {"pnpl/LibriBrain": [f"Sherlock{i}" for i in range(1, 8)],
         "pnpl/LibriBrain2": ["Sherlock8", "Sherlock9", "TIMIT", "MOCHATIMIT", "TheMoth"]}


def tree(repo, path):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}?recursive=true"
    out, cursor = [], None
    while True:
        u = url + (f"&cursor={cursor}" if cursor else "")
        with urllib.request.urlopen(u, timeout=60) as r:
            page = json.load(r)
            link = r.headers.get("Link", "")
        out += page
        m = re.search(r'cursor=([^&>]+)[^>]*>; rel="next"', link)
        if not m:
            return out
        cursor = m.group(1)


def main():
    tot = defaultdict(lambda: [0, 0])
    for repo, tasks in REPOS.items():
        for t in tasks:
            for f in tree(repo, f"{t}/derivatives/serialised"):
                p = f["path"]
                if p.endswith(".h5") and "/sub-0_" in "/" + p.split("/")[-1] and "sub-0_" in p:
                    tot[t][0] += f.get("size", 0)
                    tot[t][1] += 1
    grand = 0
    for t, (s, n) in tot.items():
        grand += s
        print(f"{t:12s} files={n:3d}  {s/1e9:7.1f} GB  ~{s/1e9/1.105:5.1f} h")
    print(f"{'TOTAL':12s}           {grand/1e9:7.1f} GB  ~{grand/1e9/1.105:5.1f} h  (float32, 250 Hz)")
    print(f"as float16 at 250 Hz: {grand/2e9:.1f} GB")


if __name__ == "__main__":
    main()
