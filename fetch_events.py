"""Download all sub-0 word event TSVs (small) for every corpus into data/events/."""
import json
import os
import urllib.request

D = "/home/rumo/Work/python/competitions/libribrain2026/data/events/"
REPOS = {"pnpl/LibriBrain": [f"Sherlock{i}" for i in range(1, 8)],
         "pnpl/LibriBrain2": ["Sherlock8", "Sherlock9", "TIMIT", "MOCHATIMIT", "TheMoth"]}


def main():
    os.makedirs(D, exist_ok=True)
    n = 0
    for repo, tasks in REPOS.items():
        for t in tasks:
            url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{t}/derivatives/events"
            for f in json.load(urllib.request.urlopen(url, timeout=60)):
                p = f["path"]
                name = os.path.basename(p)
                if not name.startswith("sub-0_") or not name.endswith("_events.tsv"):
                    continue
                dst = D + name
                if not os.path.exists(dst) or os.path.getsize(dst) != f.get("size"):
                    urllib.request.urlretrieve(f"https://huggingface.co/datasets/{repo}/resolve/main/{p}", dst)
                n += 1
    print(f"{n} event files in {D}")


if __name__ == "__main__":
    main()
