"""Compatibility patches applied to the dascoli-word-decoding clone (infra only).

Each patch is an exact string replacement that must match exactly once.
Run: python apply_patches.py <repo_root>
"""
import sys
from pathlib import Path

PATCHES = [
    # 1. wandb / pytorch_lightning are only needed when use_wandb=True; import lazily.
    ("sentence_decoding/main.py",
     "import pydantic\nimport wandb\nimport yaml\n",
     "import pydantic\nimport yaml\n"),
    ("sentence_decoding/main.py",
     "from pytorch_lightning.loggers import WandbLogger\n",
     "WandbLogger = tp.Any  # PATCH: lazy import (wandb not installed)\n"),
    ("sentence_decoding/main.py",
     "        if self.use_wandb:\n            print(self.project)\n            wandb.login()\n",
     "        if self.use_wandb:\n            import wandb  # PATCH: lazy import\n"
     "            from lightning.pytorch.loggers import WandbLogger\n\n"
     "            print(self.project)\n            wandb.login()\n"),
    # 2. kenlm is only needed for LM beam decoding (lm_path=None here); import lazily.
    ("sentence_decoding/decoder.py",
     "import kenlm\nimport torch\n",
     "import torch\n\ntry:  # PATCH: kenlm optional (only used when lm_path is set)\n"
     "    import kenlm\nexcept ImportError:  # pragma: no cover\n    kenlm = None\n"),
    ("sentence_decoding/decoder.py",
     "        self, sentence: str = \"\", score: float = 0.0, lm_state: kenlm.State = None\n",
     "        self, sentence: str = \"\", score: float = 0.0, lm_state=None\n"),
    # 3. Data cleaning: 6 of the 780,228 sub-0 word rows (Sherlock5 ses-10/15, Sherlock6 ses-11,
    #    TheMoth ses-9/14/15; none in Sherlock1) have a negative duration, which neuralset's Word
    #    event rejects (duration >= 0) and aborts loading. Drop those words, with a logged count.
    ("neuralset/neuralset/studies/libribrain100.py",
     '        words = words.loc[words.segment != ""]\n',
     '        words = words.loc[words.segment != ""]\n'
     '        # PATCH: drop words with a negative duration (Word requires duration >= 0)\n'
     '        _dur = pd.to_numeric(_column_or_default(words, "duration", 0.0), errors="coerce")\n'
     '        _neg = (_dur < 0).to_numpy()\n'
     '        if _neg.any():\n'
     '            print(f"LibriBrain100 {self.run_key}: dropping {int(_neg.sum())} word(s) with "\n'
     '                  f"negative duration {_dur[_neg].tolist()}", flush=True)\n'
     '            words = words.loc[~_neg]\n'),
]


def main(root):
    root = Path(root)
    for rel, old, new in PATCHES:
        p = root / rel
        s = p.read_text()
        if new in s:  # (patch 3's new text contains its old text)
            print(f"already applied: {rel}: {old.splitlines()[0][:60]!r}")
            continue
        n = s.count(old)
        assert n == 1, f"{rel}: expected 1 match, found {n}: {old[:80]!r}"
        p.write_text(s.replace(old, new))
        print(f"patched: {rel}: {old.splitlines()[0][:60]!r}")


if __name__ == "__main__":
    main(sys.argv[1])
