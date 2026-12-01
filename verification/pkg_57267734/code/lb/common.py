"""Shared constants and helpers."""
import re

SFREQ = 250.0
N_CH = 306
PROC = "bads+headpos+sss+notch+bp+ds"
REPO_OF_TASK = {**{f"Sherlock{i}": "pnpl/LibriBrain" for i in range(1, 8)},
                "Sherlock8": "pnpl/LibriBrain2", "Sherlock9": "pnpl/LibriBrain2",
                "TIMIT": "pnpl/LibriBrain2", "MOCHATIMIT": "pnpl/LibriBrain2", "TheMoth": "pnpl/LibriBrain2"}
HOLDOUT_REPO = "pnpl/LibriBrain-Competition-2026"

# Competition vocabulary, in submission column order (pnpl/competition/data/vocabulary.csv).
VOCAB50 = ["is", "the", "a", "to", "it", "i", "not", "was", "we", "be", "he", "that", "have", "this",
           "they", "of", "there", "and", "are", "in", "but", "will", "so", "all", "my", "for", "she",
           "were", "any", "really", "at", "out", "our", "am", "it’s", "had", "him", "an", "very",
           "has", "do", "can", "time", "think", "good", "always", "new", "people", "as", "on"]
MOSES50 = ["am", "are", "bad", "bring", "clean", "closer", "comfortable", "coming", "computer", "do",
           "faith", "family", "feel", "glasses", "going", "good", "goodbye", "have", "hello", "help",
           "here", "hope", "how", "hungry", "i", "is", "it", "like", "music", "my", "need", "no", "not",
           "nurse", "okay", "outside", "please", "right", "success", "tell", "that", "they", "thirsty",
           "tired", "up", "very", "what", "where", "yes", "you"]


def norm_word(w):
    """Lowercase, curly->straight apostrophe, keep only letters and apostrophes."""
    return re.sub(r"[^a-z']", "", str(w).lower().replace("’", "'").replace("`", "'")).strip("'")


VOCAB50_NORM = [norm_word(w) for w in VOCAB50]
assert len(set(VOCAB50_NORM)) == 50


def session_id(task, ses, run, subject="0"):
    base = f"{task}_ses-{ses}_run-{run}"
    return base if str(subject) == "0" else f"sub-{subject}_{base}"


def repo_of(task, subject="0"):
    """HF repo holding a session. Broad subjects (sub-1..32, Sherlock1) live in pnpl/LibriBrain2."""
    return REPO_OF_TASK[task] if str(subject) == "0" else "pnpl/LibriBrain2"


def h5_relpath(task, ses, run, subject="0"):
    n = int(subject)
    if n == 0:
        return f"{task}/derivatives/serialised/sub-0_ses-{ses}_task-{task}_run-{run}_proc-{PROC}_meg.h5"
    if n <= 12:      # broad, full sessions
        return f"{task}/derivatives/serialised/sub-{n}_ses-{ses}_task-{task}_run-{run}_proc-{PROC}_meg.h5"
    desc = "firsthalf" if n <= 22 else "firstquarter"     # broad, truncated sessions
    return (f"{task}/derivatives/serialised_competition/"
            f"sub-{n}_ses-{ses}_task-{task}_run-{run}_proc-{PROC}_desc-{desc}_meg.h5")


def events_relpath(task, ses, run, subject="0"):
    return f"{task}/derivatives/events/sub-{int(subject)}_ses-{ses}_task-{task}_run-{run}_events.tsv"
