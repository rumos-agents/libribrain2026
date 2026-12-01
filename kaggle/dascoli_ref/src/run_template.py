#!/usr/bin/env python
"""d'Ascoli et al. 2025 reference model on LibriBrain100 (default split), as one Kaggle script.

Built by src/build_run.py from src/run_template.py: the organisers' repository code
(neuralset, neuraltrain, sentence_decoding; with the infra-only patches listed in
README.md) is embedded below as a base64 zip and extracted at start.

Default split (sentence_decoding/grids/libribrain100.py):
  train sub-0 Sherlock1 ses 1-10 run 1 | val ses 11 run 2 | test ses 12 run 2

Local smoke mode (env): DASCOLI_SMOKE=1 DASCOLI_TEMP=<dir> DASCOLI_OUT=<dir> DASCOLI_SKIP_PIP=1
"""
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

T0 = time.time()

# --------------------------------------------------------------------------------------
# Settings (infra only; model/data/loss/metric come unchanged from the repo grid)
# --------------------------------------------------------------------------------------
TEMP = Path(os.environ.get("DASCOLI_TEMP", "/kaggle/temp"))
OUT = Path(os.environ.get("DASCOLI_OUT", "/kaggle/working"))
try:
    TEMP.mkdir(parents=True, exist_ok=True)
except OSError:  # fall back if /kaggle/temp is not writable
    TEMP = Path("/tmp/dascoli_temp")
    TEMP.mkdir(parents=True, exist_ok=True)
SMOKE = os.environ.get("DASCOLI_SMOKE", "0") == "1"
SKIP_PIP = os.environ.get("DASCOLI_SKIP_PIP", "0") == "1"
SAVE_BEST_WEIGHTS = os.environ.get("DASCOLI_SAVE_WEIGHTS", "1") == "1"  # best_state_dict.pt (fp32)
# Holdout npz files: local dir (smoke) or downloaded from the HF competition repo.
HOLDOUT_DIR = os.environ.get("DASCOLI_HOLDOUT_DIR", "")
HOLDOUT_URL = ("https://huggingface.co/datasets/pnpl/LibriBrain-Competition-2026/resolve/main/"
               "COMPETITION_HOLDOUT/{}")
HOLDOUT_FILES = {"sentence": "subj00_holdout01_sentence.npz", "word": "subj00_holdout2_word.npz"}
# Competition vocabulary in submission column order (note the curly apostrophe in "it’s").
VOCAB50 = ["is", "the", "a", "to", "it", "i", "not", "was", "we", "be", "he", "that", "have", "this",
           "they", "of", "there", "and", "are", "in", "but", "will", "so", "all", "my", "for", "she",
           "were", "any", "really", "at", "out", "our", "am", "it’s", "had", "him", "an", "very",
           "has", "do", "can", "time", "think", "good", "always", "new", "people", "as", "on"]
N_HOLDOUT_ROWS = 960

# ---- optional run modes (all default OFF = the original Kaggle recipe) -----------------
# DASCOLI_ALL_SUB0=1: train on every sub-0 LibriBrain100 run except Sherlock1 ses-11 run 2 (val)
#   and ses-12 run 2 (test), overriding pnpl's own partitions (its other val/test runs -> train).
ALL_SUB0 = os.environ.get("DASCOLI_ALL_SUB0", "0") == "1"
QUERY_OVERRIDE = os.environ.get("DASCOLI_QUERY", "")  # e.g. a few sessions for a smoke test
N_SUBJECTS = os.environ.get("DASCOLI_N_SUBJECTS", "")  # subject slots (500 in the repo config)
N_EPOCHS = os.environ.get("DASCOLI_N_EPOCHS", "")  # smoke only
LIMIT_TRAIN_BATCHES = os.environ.get("DASCOLI_LIMIT_TRAIN_BATCHES", "")  # smoke only
NUM_WORKERS = os.environ.get("DASCOLI_NUM_WORKERS", "")
# DASCOLI_TRUNC_AUG=1: for a random half of the training words, zero the 3 s window after a cut
#   drawn from the holdout sentence rows' available seconds after onset (after baseline+clamp,
#   exactly like the inference-time zero-fill).
TRUNC_AUG = os.environ.get("DASCOLI_TRUNC_AUG", "0") == "1"
TRUNC_AUG_P = 0.5
# avail_s of the 868 holdout sentence rows (kaggle_runs/dascoli-ref-v2/holdout_dascoli_scores.npz,
# kind == "sentence"; min 1.022, median 1.941, max 4.12 s)
HOLDOUT_SENTENCE_AVAIL_S = [
    1.904, 1.724, 1.594, 1.384, 1.204, 2.608, 2.598, 2.508, 1.828, 1.668, 1.458, 3.256, 2.806,
    2.216, 2.086, 1.626, 2.432, 2.352, 2.062, 1.892, 1.812, 1.512, 1.402, 1.222, 2.828, 2.588,
    2.168, 1.778, 1.628, 1.378, 2.748, 2.618, 2.408, 1.838, 1.678, 2.140, 1.920, 1.640, 1.560,
    1.430, 2.288, 2.108, 1.868, 1.458, 1.318, 2.260, 2.150, 1.990, 1.500, 1.360, 2.152, 1.862,
    1.712, 1.422, 2.940, 2.730, 2.590, 2.540, 2.110, 1.680, 1.320, 1.230, 2.488, 2.248, 1.798,
    1.688, 1.912, 1.682, 1.302, 1.162, 2.580, 2.390, 2.040, 1.840, 1.570, 1.520, 1.370, 2.768,
    2.478, 2.308, 1.858, 1.748, 2.820, 2.680, 2.530, 2.380, 2.110, 1.910, 1.700, 1.530, 2.292,
    2.172, 1.852, 1.442, 1.372, 2.508, 2.368, 2.068, 1.558, 1.338, 2.688, 2.398, 2.228, 1.908,
    1.408, 2.448, 2.188, 2.088, 2.018, 1.558, 1.458, 2.380, 1.960, 1.810, 1.660, 1.550, 1.490,
    1.672, 1.612, 1.422, 1.272, 2.808, 2.668, 2.458, 2.358, 1.988, 1.848, 1.498, 1.188, 2.384,
    2.324, 2.184, 1.964, 1.674, 1.574, 1.184, 3.092, 2.652, 2.232, 1.752, 2.636, 2.476, 2.346,
    2.126, 2.046, 1.696, 1.396, 1.276, 3.048, 2.888, 2.678, 1.898, 1.418, 2.540, 2.400, 1.810,
    1.650, 1.490, 3.648, 3.568, 3.178, 3.018, 2.618, 2.038, 1.518, 2.532, 2.242, 2.062, 1.872,
    1.822, 1.452, 2.288, 2.218, 1.668, 1.468, 3.160, 2.910, 2.590, 2.280, 1.840, 1.510, 2.920,
    2.790, 1.970, 1.770, 1.510, 1.440, 4.120, 3.550, 3.290, 2.370, 2.170, 1.670, 2.668, 2.278,
    1.978, 1.858, 1.788, 1.248, 2.680, 2.540, 2.310, 2.260, 1.840, 1.510, 1.320, 2.612, 2.512,
    2.382, 2.172, 1.662, 1.552, 1.262, 2.780, 3.220, 3.060, 2.880, 2.570, 2.440, 2.270, 1.590,
    1.410, 2.640, 2.510, 2.160, 1.830, 1.660, 1.390, 2.128, 2.038, 1.738, 1.678, 1.338, 1.198,
    2.292, 2.092, 1.862, 1.692, 1.382, 2.488, 1.928, 1.628, 1.518, 1.268, 2.340, 2.180, 2.090,
    1.960, 1.410, 2.128, 2.108, 1.618, 1.438, 1.378, 2.456, 2.376, 2.196, 1.726, 1.586, 1.940,
    1.590, 1.460, 1.390, 1.848, 1.688, 1.428, 1.268, 2.380, 2.200, 1.650, 1.450, 2.480, 2.290,
    1.660, 1.450, 1.952, 1.652, 1.572, 1.352, 1.212, 2.160, 1.970, 1.780, 1.510, 2.400, 2.210,
    2.070, 1.880, 1.350, 2.080, 1.850, 1.730, 1.650, 1.270, 2.680, 2.640, 2.400, 2.260, 1.990,
    1.510, 1.330, 2.572, 2.352, 1.922, 1.752, 1.362, 1.122, 3.508, 3.488, 2.898, 2.828, 2.118,
    1.878, 1.828, 1.588, 2.248, 2.108, 1.788, 1.588, 1.298, 2.660, 2.530, 2.340, 2.290, 2.090,
    1.950, 1.520, 1.350, 2.800, 2.610, 2.320, 2.100, 1.570, 1.940, 1.830, 1.640, 1.450, 3.044,
    2.884, 2.724, 2.034, 1.874, 1.504, 1.344, 2.792, 2.662, 2.332, 2.172, 1.942, 1.402, 2.508,
    1.978, 1.778, 1.368, 1.238, 2.500, 2.380, 1.910, 1.750, 1.240, 2.440, 2.300, 1.980, 1.810,
    1.480, 1.360, 1.210, 2.100, 1.900, 1.560, 1.360, 2.240, 1.950, 1.760, 1.350, 1.080, 2.432,
    2.212, 1.792, 1.682, 1.562, 3.032, 2.362, 2.182, 1.882, 1.602, 1.452, 1.392, 2.452, 2.222,
    1.892, 1.442, 1.132, 1.022, 3.112, 3.012, 2.552, 2.282, 1.982, 1.702, 1.332, 2.060, 1.720,
    1.520, 1.410, 1.040, 2.400, 2.300, 2.140, 1.700, 2.620, 2.390, 1.980, 1.800, 1.660, 1.400,
    1.120, 2.352, 2.162, 2.042, 1.692, 1.362, 2.088, 1.818, 1.648, 1.268, 3.032, 3.012, 2.902,
    2.262, 2.072, 1.952, 1.742, 1.132, 1.792, 1.712, 1.552, 1.362, 1.292, 2.640, 2.530, 2.410,
    2.340, 1.870, 1.440, 2.492, 2.002, 1.772, 1.582, 1.372, 3.292, 2.522, 1.962, 1.412, 2.768,
    2.538, 2.328, 1.918, 1.358, 2.112, 1.912, 1.572, 1.222, 1.092, 2.440, 2.330, 2.040, 1.830,
    1.600, 1.440, 1.330, 1.260, 3.292, 2.842, 2.382, 1.952, 1.382, 2.320, 2.220, 1.670, 1.560,
    1.370, 1.230, 3.668, 3.478, 3.218, 3.078, 2.238, 2.038, 1.728, 1.588, 1.298, 2.612, 2.252,
    2.092, 1.952, 1.772, 1.432, 2.916, 2.846, 2.656, 2.506, 2.276, 2.026, 1.966, 1.656, 1.326,
    2.208, 2.038, 1.558, 1.318, 2.540, 2.380, 1.990, 1.920, 1.340, 2.020, 1.850, 1.560, 1.390,
    2.412, 2.292, 2.112, 2.042, 1.642, 1.502, 2.880, 2.380, 2.190, 1.590, 1.490, 1.130, 2.700,
    2.280, 1.820, 1.670, 1.450, 2.560, 2.430, 2.280, 1.890, 1.740, 1.500, 1.290, 2.400, 2.380,
    2.300, 2.160, 1.680, 1.350, 1.240, 2.880, 2.500, 1.830, 1.640, 1.160, 2.580, 2.440, 1.870,
    1.610, 1.560, 2.348, 2.168, 2.018, 1.758, 1.488, 1.308, 2.536, 2.326, 2.136, 1.806, 1.526,
    1.416, 2.920, 2.440, 2.100, 1.560, 1.430, 2.472, 2.192, 1.622, 1.372, 1.252, 2.812, 2.752,
    2.492, 2.372, 2.112, 1.602, 1.340, 2.760, 2.490, 2.170, 1.760, 1.500, 1.380, 1.160, 2.044,
    2.024, 1.894, 1.834, 1.314, 2.172, 1.972, 1.712, 1.542, 1.212, 2.160, 1.930, 1.580, 2.720,
    2.590, 2.180, 1.510, 1.350, 1.988, 1.858, 1.618, 1.498, 1.208, 3.368, 3.018, 2.808, 2.348,
    1.698, 1.578, 2.300, 2.150, 2.030, 1.950, 1.540, 2.656, 2.636, 2.506, 2.156, 1.446, 1.306,
    1.216, 2.608, 2.378, 2.208, 1.938, 1.708, 1.548, 1.268, 2.260, 2.090, 1.890, 1.790, 2.448,
    1.848, 1.658, 1.368, 1.118, 2.628, 2.528, 2.318, 1.978, 1.868, 1.728, 1.458, 2.600, 2.210,
    2.040, 1.880, 1.260, 3.220, 3.080, 2.680, 1.950, 1.430, 2.900, 2.760, 2.470, 2.200, 1.980,
    1.270, 1.976, 1.876, 1.586, 1.416, 1.226, 2.340, 2.110, 1.850, 1.390, 1.220, 2.052, 1.832,
    1.702, 1.642, 1.382, 1.984, 1.914, 1.624, 1.524, 1.374, 3.468, 3.358, 2.958, 2.588, 2.078,
    1.578, 3.280, 2.830, 1.970, 1.770, 2.580, 2.050, 1.890, 1.640, 1.410, 2.692, 2.512, 2.282,
    2.132, 2.082, 1.792, 1.342, 1.222, 2.620, 2.420, 2.300, 1.780, 1.530, 1.130, 2.840, 2.640,
    2.180, 2.080, 1.770, 1.370, 2.112, 1.892, 1.832, 1.492, 1.302, 1.132, 2.068, 1.838, 1.668,
    1.308, 2.140, 1.650, 1.440, 1.360, 2.692, 2.472, 2.042, 1.842, 1.762, 1.372, 2.360, 2.100,
    1.600, 1.450, 2.120, 1.920, 1.740, 1.520, 2.520, 2.500, 2.430, 2.200, 1.780, 1.550, 1.310,
    2.840, 2.640, 2.070, 1.880, 1.770, 1.440, 1.310, 1.904, 1.704, 1.514, 2.560, 2.430, 2.120,
    1.830, 1.740, 1.180, 3.488, 3.328, 3.078, 2.308, 2.158, 1.838, 1.298, 2.512, 2.372, 2.242,
    1.882, 1.832, 1.242, 2.232, 2.102, 1.812, 1.662, 1.602, 1.262, 1.052, 2.184, 2.114, 1.784,
    1.594, 1.334, 2.168, 2.108, 1.958, 1.478, 1.358, 1.178, 2.580, 2.410, 2.100, 1.850, 1.730,
    1.460, 3.180, 2.950, 2.310, 2.130, 2.000, 1.930, 1.470, 2.880, 2.410, 2.230, 1.850, 1.730,
    1.420, 2.880, 2.510, 2.200, 1.950, 1.680, 2.248, 1.898, 1.758, 1.648, 1.318, 1.188, 2.220,
    2.200, 2.110, 1.860, 1.750, 1.350, 1.210, 2.380, 2.220, 2.070, 1.900, 1.850, 1.590, 2.504,
    2.294, 1.914, 1.774, 1.454, 2.620, 2.400, 2.270, 2.040, 1.860, 1.600
]
# Kaggle sessions die at 12 h; stop training (then test on best ckpt) after this.
MAX_TRAIN_HOURS = float(os.environ.get("DASCOLI_MAX_TRAIN_HOURS", "4.0"))

CODE_DIR = TEMP / "dascoli"
SAVEPATH = TEMP / "runs"
DATAPATH = TEMP / "data"
LB100_PATH = Path(os.environ.get("DASCOLI_LB100_PATH", str(TEMP / "libribrain100")))

# Exact versions used in the local smoke test (torch family is NOT touched: the
# installed Kaggle torch/torchvision/torchaudio are pinned via a constraints file).
PIP_PINNED = [
    "pnpl==0.2.0",
    "exca==0.5.29",
    "lightning==2.6.6",
    "torchmetrics==1.9.0",
    "x-transformers==2.31.6",
    "transformers==5.18.0",
    "tokenizers==0.23.2",
    "huggingface_hub==1.33.0",
    "sentencepiece==0.2.2",
    "braindecode==1.8.1",
    "mne==1.13.2",
    "h5py==3.16.0",
    "pydantic==2.13.5",
    "pandas==3.0.6",
    "numpy==2.5.3",
    "scipy==1.18.1",
    "scikit-learn==1.9.1",
    "pyarrow==25.0.1",
    "nibabel==5.4.2",
    "pyyaml==6.0.3",
]
PIP_UNPINNED = [p.split("==")[0] for p in PIP_PINNED]

CODE_ZIP_B64 = "@@CODE_ZIP_B64@@"


# --------------------------------------------------------------------------------------
# Logging: tee stdout/stderr into OUT/ref_log.txt
# --------------------------------------------------------------------------------------
class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        try:
            self.fh.write(s)
            self.fh.flush()
        except Exception:
            pass
        return len(s)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.stream.fileno()


OUT.mkdir(parents=True, exist_ok=True)
_LOG_FH = open(OUT / "ref_log.txt", "a", buffering=1)
sys.stdout = _Tee(sys.stdout, _LOG_FH)
sys.stderr = _Tee(sys.stderr, _LOG_FH)


def log(msg):
    print(f"[REF {time.time() - T0:8.0f}s] {msg}", flush=True)


def run_cmd(cmd):
    log("$ " + " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = "\n".join(p.stdout.strip().splitlines()[-25:])
    print(tail, flush=True)
    return p.returncode


# --------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------
def pip_install():
    from importlib import metadata

    cons = []
    for name in ["torch", "torchvision", "torchaudio"]:
        try:
            cons.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    cfile = TEMP / "torch_constraints.txt"
    cfile.write_text("\n".join(cons) + "\n")
    log(f"torch constraints: {cons}")
    base = [sys.executable, "-m", "pip", "install", "-q", "--no-input", "-c", str(cfile)]
    rc = run_cmd(base + PIP_PINNED)
    if rc != 0:
        log("pinned install failed -> retrying with unpinned versions (torch still constrained)")
        rc = run_cmd(base + PIP_UNPINNED)
        if rc != 0:
            raise RuntimeError("pip install failed")
    for name in ["torch", "torchvision", "torchaudio"] + PIP_UNPINNED:
        try:
            print(f"  {name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"  {name}: not installed")


def extract_code():
    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    CODE_DIR.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP_B64))) as zf:
        zf.extractall(CODE_DIR)
    for p in [CODE_DIR / "neuraltrain", CODE_DIR / "neuralset", CODE_DIR]:
        sys.path.insert(0, str(p))
    log(f"extracted repo code to {CODE_DIR}")


def set_env():
    for p in [SAVEPATH / "cache", SAVEPATH / "results", DATAPATH, LB100_PATH]:
        p.mkdir(parents=True, exist_ok=True)
    os.environ["SAVEPATH"] = str(SAVEPATH)
    os.environ["DATAPATH"] = str(DATAPATH)
    os.environ["LIBRIBRAIN100_PATH"] = str(LB100_PATH)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["WANDB_MODE"] = "disabled"


# --------------------------------------------------------------------------------------
# Lightning hooks added around the unchanged Experiment.fit (logging/safety only)
# --------------------------------------------------------------------------------------
def make_trainer_proxy(folder, history_path, monitor):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback, TQDMProgressBar
    from lightning.pytorch.loggers import CSVLogger

    def _num(v):
        try:
            return float(v)
        except Exception:
            return None

    class History(Callback):
        """Append trainer.callback_metrics to a jsonl after every validation/test run."""

        def __init__(self):
            self.t_fit = None
            self.stage_tag = "fit"

        def _dump(self, trainer, kind):
            row = {
                "kind": kind,
                "stage": self.stage_tag,
                "epoch": int(trainer.current_epoch),
                "global_step": int(trainer.global_step),
                "elapsed_s": round(time.time() - T0, 1),
            }
            row.update({k: _num(v) for k, v in trainer.callback_metrics.items()})
            with open(history_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            m = row.get(monitor)
            acc1 = row.get(monitor.replace("acc10", "acc1"))
            log(
                f"{kind} stage={self.stage_tag} epoch={row['epoch']} step={row['global_step']} "
                f"{monitor}={m} acc1_macro={acc1} "
                f"train_loss={row.get('train_transformer_loss')} val_loss={row.get('val_transformer_loss')}"
            )

        def on_fit_start(self, trainer, pl_module):
            self.t_fit = time.time()
            n = sum(p.numel() for p in pl_module.parameters() if not isinstance(
                p, __import__("torch").nn.parameter.UninitializedTensorMixin))
            parts = {name: sum(p.numel() for p in mod.parameters() if not isinstance(
                p, __import__("torch").nn.parameter.UninitializedTensorMixin))
                for name, mod in pl_module.named_children() if name in ("model", "transformer")}
            self.n_params = {"total": n, **parts}
            log(f"parameters: {self.n_params}")

        def on_train_epoch_start(self, trainer, pl_module):
            self.t_epoch = time.time()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            k = batch_idx + 1
            if k in (10, 50, 100, 200) or k % 500 == 0:
                import torch

                dt = (time.time() - self.t_epoch) / k
                g = (torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9) \
                    if torch.cuda.is_available() else (0.0, 0.0)
                self.gpu_peak = g
                tot = trainer.num_training_batches
                x = batch.data["neuro"]  # fraction of windows whose last 0.2 s is all zero
                z = float((x[..., -10:].abs().amax(dim=(1, 2)) == 0).float().mean())
                log(f"  epoch {trainer.current_epoch} batch {k}/{tot}: zero-tail frac {z:.2f}; "
                    f"{dt:.3f} s/batch "
                    f"(epoch ~{dt * tot / 60:.1f} min) gpu peak alloc {g[0]:.2f} GB reserved "
                    f"{g[1]:.2f} GB rss {rss_tree_gb()}")

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            self._dump(trainer, "val")

        def on_test_end(self, trainer, pl_module):
            self._dump(trainer, "test")

        def on_train_epoch_end(self, trainer, pl_module):
            if self.t_fit is None:
                return
            hours = (time.time() - self.t_fit) / 3600
            import torch

            if torch.cuda.is_available():
                self.gpu_peak = (torch.cuda.max_memory_allocated() / 1e9,
                                 torch.cuda.max_memory_reserved() / 1e9)
            log(f"train epoch {trainer.current_epoch} done in "
                f"{(time.time() - self.t_epoch) / 60:.1f} min, fit time {hours:.2f} h, "
                f"gpu peak {getattr(self, 'gpu_peak', None)}")
            if hours > MAX_TRAIN_HOURS:
                log(f"MAX_TRAIN_HOURS={MAX_TRAIN_HOURS} exceeded -> stopping training")
                trainer.should_stop = True

    history = History()

    class Trainer(pl.Trainer):
        def __init__(self, *args, **kwargs):
            cbs = list(kwargs.pop("callbacks", None) or [])
            cbs += [history, TQDMProgressBar(refresh_rate=50)]
            kwargs["callbacks"] = cbs
            if kwargs.get("logger") is None:  # use_wandb=False -> CSV logger in run folder
                kwargs["logger"] = CSVLogger(save_dir=str(folder), name="csv_logs", version="")
            kwargs.setdefault("default_root_dir", str(folder))
            # InitialEvaluation calls trainer.validate_loop.run(), which runs under
            # torch.inference_mode; the never-reset BLEU/WER states then become inference
            # tensors and the next in-fit validation (no_grad) fails on their in-place update
            # (current torchmetrics). no_grad everywhere gives identical numbers.
            kwargs.setdefault("inference_mode", False)
            if LIMIT_TRAIN_BATCHES:  # smoke only
                kwargs["limit_train_batches"] = int(LIMIT_TRAIN_BATCHES)
            super().__init__(*args, **kwargs)

    class PlProxy:
        def __getattr__(self, name):
            if name == "Trainer":
                return Trainer
            return getattr(pl, name)

    return PlProxy(), history


# --------------------------------------------------------------------------------------
# Per-word retrieval scores (same computation as TestRetrieval._get_retrieval_metrics)
# --------------------------------------------------------------------------------------
def export_word_scores(pt_path, vocab, out_prefix):
    import numpy as np
    import pandas as pd
    import torch
    from neuraltrain.metrics import Rank
    from sentence_decoding.utils import agg_per_group

    full = torch.load(pt_path, weights_only=False)
    words = [str(w) for w in full["text"]]
    vset = {w.lower() for w in vocab}
    idx = [i for i, w in enumerate(words) if w.lower() in vset]
    y_pred, y_true = full["y_pred"][idx], full["y_true"][idx]
    groups = [words[i] for i in idx]
    # candidate set: one target embedding per vocab word present in this split ("first")
    agg_y_true, cand = agg_per_group(y_true, groups=groups, agg_func="first")
    scores = Rank._compute_sim(y_pred, agg_y_true).numpy()  # cosine (target-normalised)
    true_ix = np.array([cand.index(g) for g in groups])
    true_s = scores[np.arange(len(groups)), true_ix][:, None]
    rank = ((scores > true_s).sum(1) + (scores >= true_s).sum(1) - 1) / 2  # TopkAcc tie rule
    top10 = rank < 10
    df = pd.DataFrame({
        "word": groups,
        "sequence_id": [full["sequence_id"][i] for i in idx],
        "timeline": [full["timeline"][i] for i in idx],
        "rank": rank,
        "top10": top10,
    })
    sc = pd.DataFrame(scores, columns=[f"s_{c}" for c in cand])
    pd.concat([df, sc], axis=1).to_csv(f"{out_prefix}_word_scores.csv", index=False)
    np.savez_compressed(f"{out_prefix}_word_scores.npz", scores=scores, candidates=np.array(cand),
                        words=np.array(groups), rank=rank)
    per_word = df.groupby("word").top10.mean()
    per_word1 = (df.assign(t1=rank < 1)).groupby("word").t1.mean()
    pd.DataFrame({"n": df.groupby("word").size(), "acc10": per_word, "acc1": per_word1}).to_csv(
        f"{out_prefix}_per_word.csv")
    return {
        "n_items": int(len(groups)),
        "n_candidates": int(len(cand)),
        "recomputed_acc10_macro": float(per_word.mean()),
        "recomputed_acc1_macro": float(per_word1.mean()),
        "recomputed_acc10_micro": float(top10.mean()),
    }


# --------------------------------------------------------------------------------------
# Standalone inference on raw 250 Hz MEG epochs (mirrors the pipeline exactly)
#
# Pipeline chain (neuralset.features.neuro.Meg with the libribrain100 config), per recording:
#   _get_preprocessed_data: pick("meg") -> raw.filter(0.1, 40) (MNE FIR defaults)
#     -> raw.resample(50) -> sklearn RobustScaler().fit_transform over ALL samples of
#     that recording, per channel (statistics are per recording).
#   _get (per word): window [onset+start+offset, +duration] = [onset, onset+3 s]
#     -> 150 samples from round(onset*50); baseline: subtract the per-channel mean of the
#     window's first 0.5 s (25 samples); windows reaching past the data end are zero-filled
#     (neuralset initialises the output with zeros and baselines only the available data);
#     clamp to +-5.
#   Model: SimpleConvTimeAgg(x, subject_id, channel_positions) -> L2-normalise ->
#     TransformerEncoder over the words of one "sequence" (segments sharing
#     (sequence_id = pnpl sentenceidx, timeline) WITHIN one batch of 128) -> L2-normalise.
# Here, for epochs: filter+resample each epoch's valid samples separately, fit the robust
# scaler on the concatenation of all epochs of one file, and cut each window at the end of
# its epoch (or at an explicit end time) with zeros after baseline+clamp (= what neuralset
# does at a recording end).
# --------------------------------------------------------------------------------------
def pipeline_text(word):
    """The pipeline's own word normalisation (sentence_decoding.utils.preprocess_text)."""
    import pandas as pd
    from sentence_decoding.utils import preprocess_text

    return str(preprocess_text(pd.DataFrame({"type": ["Word"], "text": [word]})).text.iloc[0])


class RawMegInference:
    def __init__(self, exp, module, ref_item, info, device):
        neuro = exp.data.neuro
        assert not neuro.apply_hilbert and not neuro.apply_proj, "unsupported Meg options"
        self.neuro = neuro
        self.freq = float(neuro.frequency)
        self.win_start = float(exp.data.start) + float(neuro.offset)
        self.nwin = max(1, int(round(float(exp.data.duration) * self.freq)))
        self.baseline = None
        if neuro.baseline is not None:
            b0, b1 = neuro.baseline
            assert 0.0 <= b0 < b1 <= float(exp.data.duration), "disjoint baseline not supported"
            self.baseline = (int(round(b0 * self.freq)), int(round(b1 * self.freq)))
        self.clamp = neuro.clamp
        self.info = info  # mne.Info of the 250 Hz recordings, already picked to MEG channels
        self.device = device
        self.module = module.to(device).eval()
        self.subject_id = ref_item.data["subject_id"]
        self.chan_pos = ref_item.data["channel_positions"]

    def filter_resample(self, x):
        """x: [n_ch, n_times] at the info's sfreq -> float64 [n_ch, n_times_out] at self.freq."""
        import mne

        raw = mne.io.RawArray(np.asarray(x, dtype=np.float64), self.info, verbose=False)
        raw = raw.pick(list(self.neuro.pick_types), verbose=False)
        if self.neuro.filter is not None:
            raw.load_data()
            # n_jobs only parallelises over channels; numerics identical to the pipeline's -1
            raw.filter(self.neuro.filter[0], self.neuro.filter[1], n_jobs=1, verbose=False)
        if self.freq != raw.info["sfreq"]:
            raw.load_data()
            raw = raw.resample(self.freq, n_jobs=1, verbose=False)
        return raw.get_data()

    def scale_file(self, xs):
        """Fit the scaler on all (resampled) samples of one file; transform each epoch."""
        import sklearn.preprocessing

        if self.neuro.scaler is None:
            return xs
        sc = getattr(sklearn.preprocessing, self.neuro.scaler)()
        sc.fit(np.concatenate(xs, axis=1).T)
        return [sc.transform(x.T).T for x in xs]

    def preprocess_file(self, epochs):
        return self.scale_file([self.filter_resample(x) for x in epochs])

    def cut(self, xs, items):
        """items: (epoch_idx, onset_s, end_s or None), times relative to the epoch start.
        Returns windows float32 [N, n_ch, nwin] and available samples [N]."""
        n_ch = xs[0].shape[0]
        out = torch.zeros(len(items), n_ch, self.nwin, dtype=torch.float32)
        avail = np.zeros(len(items), dtype=int)
        for k, (e, onset, end) in enumerate(items):
            X = xs[e]
            i0 = int(round((onset + self.win_start) * self.freq))  # Frequency.to_ind
            stop = min(i0 + self.nwin, X.shape[1])
            if end is not None:
                stop = min(stop, int(round(end * self.freq)))
            assert 0 <= i0 < stop, f"empty window: item {k} onset={onset} end={end} n={X.shape[1]}"
            d = torch.from_numpy(np.ascontiguousarray(X[:, i0:stop])).float()
            if self.baseline is not None:
                d -= d[:, self.baseline[0]:self.baseline[1]].mean(1, keepdim=True)
            out[k, :, : stop - i0] = d
            avail[k] = stop - i0
        if self.clamp is not None:
            out = out.clamp(min=-self.clamp, max=self.clamp)
        return out, avail

    def predict(self, windows, sequences, cnn_bs=128, seq_bs=32):
        """windows [N, C, T]; sequences: list of lists of item indices (each item exactly once).
        Returns L2-normalised predicted embeddings [N, D] (cpu)."""
        with torch.no_grad():
            return self._predict(windows, sequences, cnn_bs, seq_bs)

    def _predict(self, windows, sequences, cnn_bs, seq_bs):
        n = len(windows)
        flat = sorted(i for s in sequences for i in s)
        assert flat == list(range(n)), "sequences must partition the items"
        m, dev = self.module, self.device
        ys = []
        for a in range(0, n, cnn_bs):
            x = windows[a:a + cnn_bs].to(dev)
            b = len(x)
            sid = self.subject_id.expand(b, *self.subject_id.shape[1:]).contiguous().to(dev)
            cp = self.chan_pos.expand(b, *self.chan_pos.shape[1:]).contiguous().to(dev)
            y = m.model(x, sid, cp)
            if y.ndim == 3:
                y = y.reshape(b, -1)
            ys.append(y / y.norm(dim=1, keepdim=True))
        y = torch.cat(ys)
        if m.transformer is None:
            return y.cpu()
        out = torch.empty_like(y)
        for a in range(0, len(sequences), seq_bs):
            grp = sequences[a:a + seq_bs]
            L = max(len(g) for g in grp)
            inp = torch.zeros(len(grp), L, y.shape[1], device=dev)
            mask = torch.zeros(len(grp), L, dtype=torch.bool, device=dev)
            for i, g in enumerate(grp):
                inp[i, : len(g)] = y[g]
                mask[i, : len(g)] = True
            o = m.transformer(inp, mask=mask)
            for i, g in enumerate(grp):
                out[g] = o[i, : len(g)]
        out = out / out.norm(dim=1, keepdim=True)
        return out.cpu()


def topk_rank(scores, true_ix):
    """Rank of the true column with the pipeline's TopkAcc tie rule."""
    true_s = scores[np.arange(len(true_ix)), true_ix][:, None]
    return ((scores > true_s).sum(1) + (scores >= true_s).sum(1) - 1) / 2


def macro_acc(scores50, texts, vocab_texts, k=10):
    """libribrain50_macro: candidates = vocab words present among `texts`; mean over words of
    the per-word top-k rate. Returns (acc_macro, n_tokens, n_candidates)."""
    vt = list(vocab_texts)
    sel = np.array([t in vt for t in texts])
    present = [w for w in vt if w in set(np.asarray(texts)[sel])]
    cols = [vt.index(w) for w in present]
    toks = np.asarray(texts)[sel]
    s = scores50[sel][:, cols]
    rank = topk_rank(s, np.array([present.index(t) for t in toks]))
    hit = rank < k
    per = [hit[toks == w].mean() for w in present]
    return float(np.mean(per)), int(sel.sum()), len(present)


def fetch_holdout(name):
    import urllib.request

    if HOLDOUT_DIR:
        return Path(HOLDOUT_DIR) / name
    dst = TEMP / "holdout" / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        for k in range(4):
            try:
                urllib.request.urlretrieve(HOLDOUT_URL.format(name), str(dst) + ".part")
                os.replace(str(dst) + ".part", dst)
                break
            except Exception as e:  # noqa
                if k == 3:
                    raise
                log(f"retry holdout download {name}: {e!r}")
                time.sleep(5 * (k + 1))
    return dst


def run_extras(exp, loaders, config, best_path, folder, summary):
    # numpy/torch are imported only after the pip step; bind them as module globals for the
    # inference helpers above
    global np, torch
    import warnings

    import numpy as np
    import torch

    import neuralset as ns
    from neuraltrain.metrics import Rank

    errors = summary.setdefault("extras_errors", [])
    dev = torch_device()
    log(f"extras on {dev}")

    # ---- best weights into the module (explicitly; independent of Lightning state) ----
    module = exp._brain_module
    sd_path = OUT / "best_state_dict.pt"
    if sd_path.exists():
        try:
            state = torch.load(sd_path, map_location="cpu", weights_only=True)
            summary["best_state_dict_weights_only_ok"] = True
        except Exception as e:  # noqa  (own file; should not happen)
            log(f"best_state_dict.pt not weights_only-loadable ({type(e).__name__}); full load")
            summary["best_state_dict_weights_only_ok"] = False
            state = torch.load(sd_path, map_location="cpu", weights_only=False)
    else:
        state = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
    state = {k: v for k, v in state.items()
             if not isinstance(v, torch.nn.parameter.UninitializedTensorMixin)}
    res = module.load_state_dict(state, strict=False)
    own = module.state_dict(keep_vars=True)
    bad = [k for k in res.missing_keys if k.startswith(("model.", "transformer."))
           and not isinstance(own[k], torch.nn.parameter.UninitializedTensorMixin)]
    log(f"loaded best weights: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    assert not bad, f"missing model weights: {bad[:5]}"
    del state

    # ---- candidate embeddings: the pipeline's own (cached) T5 feature for each word ----
    feature = exp.data.feature
    vocab_texts = [pipeline_text(w) for w in VOCAB50]
    assert vocab_texts == [w.lower() for w in config["retrieval_vocabularies"]["libribrain50"]], \
        "VOCAB50 does not map onto the repo's libribrain50 vocabulary"

    def embed(text):
        ev = ns.events.Word(start=0.0, timeline="vocab50", text=text, language="english")
        return torch.as_tensor(feature.get_static(ev)).float().reshape(-1)

    E50 = torch.stack([embed(t) for t in vocab_texts])
    e_alt = embed("it's")  # transcripts spell the contraction "It's" -> pipeline text "it's"
    all_texts = set()
    for split in ["train", "val", "test"]:
        lds = [loaders[split]] if split == "train" else loaders[split]
        for ld in lds:
            all_texts.update(str(s._trigger["text"]) for s in ld.dataset.segments)
    absent = [t for t in vocab_texts if t not in all_texts]
    summary["vocab50_columns"] = {"competition": VOCAB50, "embedded_text": vocab_texts,
                                  "absent_from_events_fresh_t5": absent,
                                  "its_contraction_in_events": "it's" in all_texts}
    log(f"vocab50 embeddings {tuple(E50.shape)}; not in any split's events (fresh T5, no "
        f"batch padding): {absent}")

    def scores_of(y):
        s50 = Rank._compute_sim(y, E50).numpy()
        alt = Rank._compute_sim(y, e_alt[None]).numpy()[:, 0]
        return s50, alt

    # ---- ses-11 (val) recording through the standalone path ---------------------------
    vds = loaders["val"][0].dataset
    segs = vds.segments
    trig = [s._trigger for s in segs]
    timelines = {str(t["timeline"]) for t in trig}
    assert len(timelines) == 1, f"val has several timelines: {timelines}"
    meg_ev = next(e for e in segs[0].event_list if type(e).__name__ == "Meg")
    assert float(meg_ev.start) == 0.0
    raw = meg_ev.read()
    raw.pick(list(exp.data.neuro.pick_types), verbose=False)
    info = raw.info
    x250 = raw.get_data()
    del raw
    ref_item = vds[0]
    inf = RawMegInference(exp, module, ref_item, info, dev)
    t = time.time()
    X = inf.preprocess_file([x250])
    del x250
    log(f"ses-11 preprocessed through the standalone path in {time.time() - t:.0f}s: "
        f"{X[0].shape}")
    check = summary.setdefault("inference_check", {"status": "FAIL"})
    try:  # compare with the pipeline's cached preprocessed recording
        rp = next(exp.data.neuro._get_preprocessed_data([meg_ev])).get_data()
        check["prep_shape_equal"] = rp.shape == X[0].shape
        check["prep_max_abs_diff"] = float(np.abs(rp - X[0]).max()) if rp.shape == X[0].shape else None
        del rp
    except Exception as e:  # noqa
        errors.append(f"prep compare: {e!r}")

    onsets = np.array([float(t_["start"]) for t_ in trig])
    durs = np.array([float(t_["duration"]) for t_ in trig])
    texts = np.array([str(t_["text"]) for t_ in trig])
    seq_ids = np.array([int(t_["sequence_id"]) for t_ in trig])
    W, avail = inf.cut(X, [(0, o, None) for o in onsets])

    # pipeline sequences: (sequence_id, timeline) groups within each eval batch
    bs = loaders["val"][0].batch_size
    seqs_kac = []
    for a in range(0, len(trig), bs):
        groups = {}
        for i in range(a, min(a + bs, len(trig))):
            groups.setdefault(seq_ids[i], []).append(i)
        seqs_kac.extend(groups.values())

    # inputs: standalone windows vs the pipeline's own loader windows
    t = time.time()
    WL = torch.zeros_like(W)
    a = 0
    for batch in loaders["val"][0]:
        b = batch.data["neuro"].shape[0]
        WL[a:a + b] = batch.data["neuro"]
        a += b
    assert a == len(W)
    check["input_max_abs_diff"] = float((W - WL).abs().max())
    log(f"val loader windows read in {time.time() - t:.0f}s")

    y_mine = inf.predict(W, seqs_kac)
    y_load = inf.predict(WL, seqs_kac)
    del WL
    full = torch.load(folder / "retrieval_outputs" / "val_0.pt", weights_only=False)
    assert [str(w) for w in full["text"]] == list(texts), "val_0.pt order differs from loader"
    y_pipe = full["y_pred"].float()
    check["ypred_max_abs_diff"] = float((y_mine - y_pipe).abs().max())
    check["ypred_loaderinput_max_abs_diff"] = float((y_load - y_pipe).abs().max())
    # pipeline's candidate embeddings (first occurrence's y_true) vs our feature lookups
    vt = vocab_texts
    first = {}
    for i, w in enumerate(texts):
        if w in vt and w not in first:
            first[w] = i
    check["cand_emb_max_abs_diff"] = float(max(
        (full["y_true"][i].float() - E50[vt.index(w)]).abs().max() for w, i in first.items()))
    # per-token cosine scores over the pipeline's 47 candidates, vs the exported ones
    ex = np.load(OUT / "val_word_scores.npz")
    cand = [str(c) for c in ex["candidates"]]
    vidx = np.array([i for i, w in enumerate(texts) if w in vt])
    s_mine = Rank._compute_sim(y_mine[vidx], E50[[vt.index(c) for c in cand]]).numpy()
    check["scores_max_abs_diff"] = float(np.abs(s_mine - ex["scores"]).max())
    rk = topk_rank(s_mine, np.array([cand.index(w) for w in texts[vidx]]))
    check["rank_mismatches"] = int((rk != ex["rank"]).sum())
    toks = texts[vidx]
    check["acc10_reproduced"] = float(np.mean([(rk[toks == w] < 10).mean() for w in cand]))
    check["acc10_pipeline_export"] = summary.get("val_word_export", {}).get("recomputed_acc10_macro")
    check["acc10_pipeline_logged"] = summary.get("val_acc10")
    check["n_tokens"], check["n_candidates"] = int(len(vidx)), len(cand)
    ref_acc = check["acc10_pipeline_export"]
    ok = (check["scores_max_abs_diff"] < 2e-3 and check["input_max_abs_diff"] < 1e-3
          and ref_acc is not None and abs(check["acc10_reproduced"] - ref_acc) <= 0.005)
    check["status"] = "pass" if ok else "FAIL"
    msg = (f"KNOWN-ANSWER CHECK {check['status']}: input maxdiff={check['input_max_abs_diff']:.2e} "
           f"prep maxdiff={check.get('prep_max_abs_diff')} "
           f"y_pred maxdiff={check['ypred_max_abs_diff']:.2e} "
           f"(loader-input {check['ypred_loaderinput_max_abs_diff']:.2e}) "
           f"cand-emb maxdiff={check['cand_emb_max_abs_diff']:.2e} "
           f"scores maxdiff={check['scores_max_abs_diff']:.2e} rank mismatches="
           f"{check['rank_mismatches']}/{len(vidx)} acc10 reproduced={check['acc10_reproduced']:.4f} "
           f"pipeline export={check['acc10_pipeline_export']} logged={check['acc10_pipeline_logged']}")
    log(msg if ok else "!" * 20 + " " + msg + " " + "!" * 20)
    del y_load

    # ---- ses-11 exports: full / sentstart-like / isolated ------------------------------
    sent_groups = {}
    for i, q in enumerate(seq_ids):
        sent_groups.setdefault(q, []).append(i)
    seqs_sent = list(sent_groups.values())
    seqs_chunk, chunk_end = [], np.zeros(len(trig))
    for g in seqs_sent:
        for c in np.array_split(np.array(g), int(np.ceil(len(g) / 9))):
            c = [int(i) for i in c]
            seqs_chunk.append(c)
            chunk_end[c] = onsets[c[-1]] + durs[c[-1]] + 1.0
    variants = {
        "full": (None, seqs_sent, "full 3 s windows, sequence = whole sentence (sequence_id)"),
        "sentstart": (chunk_end, seqs_chunk,
                      "sentence split into ceil(n/9) near-equal consecutive chunks (<=9 words); "
                      "MEG ends at last word onset+duration+1.0 s; sequence = chunk"),
        "isolated": (onsets + 1.0, [[i] for i in range(len(trig))],
                     "MEG ends 1.0 s after onset; sequence = the word alone"),
    }
    vtr = summary.setdefault("val_trunc", {})
    in_vocab = np.array([w in vt for w in texts])
    for name, (ends, seqs, desc) in variants.items():
        try:
            if ends is None:
                Wv, av = W, avail
            else:
                Wv, av = inf.cut(X, [(0, o, e) for o, e in zip(onsets, ends)])
            y = inf.predict(Wv, seqs)
            s50, alt = scores_of(y)
            acc, n_tok, n_cand = macro_acc(s50, texts, vt)
            acc1, _, _ = macro_acc(s50, texts, vt, k=1)
            seq_index = np.zeros(len(trig), dtype=int)
            for j, g in enumerate(seqs):
                seq_index[g] = j
            np.savez_compressed(
                OUT / f"val_ses11_{name}_scores.npz", scores=s50.astype(np.float32),
                scores_its_contraction=alt.astype(np.float32), words=texts, onset_s=onsets,
                duration_s=durs, avail_s=av / inf.freq, sequence_id=seq_ids, seq_index=seq_index,
                in_vocab=in_vocab, vocab50=np.array(VOCAB50), vocab_text=np.array(vt),
                timeline=np.array([str(t_["timeline"]) for t_ in trig]))
            vtr[name] = {"desc": desc, "acc10_macro_present": acc, "acc1_macro_present": acc1,
                         "n_tokens": n_tok, "n_candidates": n_cand, "n_sequences": len(seqs),
                         "mean_avail_s": float(av.mean() / inf.freq)}
            log(f"VAL ses-11 [{name}] acc10_macro({n_cand} present cand)={acc:.4f} acc1={acc1:.4f} "
                f"n_tok={n_tok} n_seq={len(seqs)} mean_avail={av.mean() / inf.freq:.2f}s")
        except Exception as e:  # noqa
            errors.append(f"val_trunc {name}: {e!r}")
            print(traceback.format_exc(), flush=True)
            log(f"EXTRAS val_trunc {name} FAILED {e!r}")
    # the batch-split (pipeline-identical) prediction, for reference
    s50, _ = scores_of(y_mine)
    vtr["full_pipeline_batching_acc10"] = macro_acc(s50, texts, vt)[0]
    del W, X, y_mine

    # ---- holdout ------------------------------------------------------------------------
    hs = np.load(fetch_holdout(HOLDOUT_FILES["sentence"]))
    hw = np.load(fetch_holdout(HOLDOUT_FILES["word"]))
    sf = float(info["sfreq"])
    assert float(hs["sfreq"]) == sf and float(hw["sfreq"]) == sf and float(hw["tmin"]) == 0.0
    meg, n_t, on, m = hs["meg"], hs["sentence_n_times"], hs["word_onsets_s"], hs["word_mask"]
    wmeg = hw["meg"]
    assert meg.shape[1] == len(info.ch_names) == wmeg.shape[1]
    assert (hs["sentence_sample_mask"] == (np.arange(meg.shape[2])[None] < n_t[:, None])).all()
    n_short = 0
    with warnings.catch_warnings(record=True) as wlist:  # filter_length > short epochs
        warnings.simplefilter("always")
        t = time.time()
        XS = inf.preprocess_file([meg[i, :, : n_t[i]] for i in range(len(n_t))])
        XW = inf.preprocess_file(list(wmeg))
        n_short = sum("longer than the signal" in str(w_.message) for w_ in wlist)
    log(f"holdout preprocessed in {time.time() - t:.0f}s ({n_short} MNE 'filter longer than "
        f"signal' warnings: expected, epochs are 1-4 s)")
    items, seqs, av_s, kind, sent_i, word_j = [], [], [], [], [], []
    for i in range(len(n_t)):
        js = np.flatnonzero(m[i])
        assert (js == np.arange(len(js))).all()
        g = []
        for j in js:
            g.append(len(items))
            items.append((i, float(on[i, j]), None))
            av_s.append(n_t[i] / sf - float(on[i, j]))
            kind.append("sentence"), sent_i.append(i), word_j.append(int(j))
        seqs.append(g)
    WS, avs = inf.cut(XS, items)
    yS = inf.predict(WS, seqs)
    items_w = [(k, 0.0, None) for k in range(len(XW))]
    WW, avw = inf.cut(XW, items_w)
    yW = inf.predict(WW, [[k] for k in range(len(XW))])
    for k in range(len(XW)):
        av_s.append(wmeg.shape[2] / sf)
        kind.append("word"), sent_i.append(-1), word_j.append(k)
    y = torch.cat([yS, yW])
    assert len(y) == N_HOLDOUT_ROWS, f"holdout rows {len(y)} != {N_HOLDOUT_ROWS}"
    s50, alt = scores_of(y)
    np.savez_compressed(
        OUT / "holdout_dascoli_scores.npz", scores=s50.astype(np.float32),
        scores_its_contraction=alt.astype(np.float32), avail_s=np.array(av_s, dtype=np.float32),
        avail_samples_50hz=np.concatenate([avs, avw]), kind=np.array(kind),
        sent_idx=np.array(sent_i), word_idx=np.array(word_j), vocab50=np.array(VOCAB50),
        vocab_text=np.array(vt))
    summary["holdout"] = {
        "n_rows": int(len(y)), "n_sentence_rows": int(len(yS)), "n_word_rows": int(len(yW)),
        "n_sentences": int(len(n_t)), "file": str(OUT / "holdout_dascoli_scores.npz"),
        "min_avail_s": float(np.min(av_s)), "mean_avail_s": float(np.mean(av_s)),
        "n_windows_truncated": int((np.concatenate([avs, avw]) < inf.nwin).sum()),
        "filter_longer_than_signal_warnings": int(n_short),
        "top1_hist": np.bincount(s50.argmax(1), minlength=50).tolist(),
    }
    log(f"HOLDOUT rows={len(y)} (sentence {len(yS)} + word {len(yW)}) -> "
        f"{OUT / 'holdout_dascoli_scores.npz'}; min avail {np.min(av_s):.2f}s")


def torch_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Server run helpers: all-sub-0 re-split, truncation augmentation, memory accounting
# --------------------------------------------------------------------------------------
def rss_gb(pid="self"):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def pss_gb(pid="self"):
    """Proportional set size: shared (forked copy-on-write) pages split between sharers."""
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            if line.startswith("Pss:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def rss_tree_gb():
    """Memory of this process and all its descendants (DataLoader workers etc.). The PSS sum is
    the honest total (RSS double-counts pages shared by forked workers)."""
    me = str(os.getpid())
    parent = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                parent[d] = open(f"/proc/{d}/stat").read().rsplit(") ", 1)[1].split()[1]
            except (OSError, IndexError):
                pass
    tree, frontier = [], [me]
    while frontier:
        kids = [c for c, pp in parent.items() if pp in frontier]
        tree += kids
        frontier = kids
    return {"main_rss": round(rss_gb(), 2), "pss_total": round(pss_gb() + sum(pss_gb(k) for k in tree), 2),
            "n_desc": len(tree)}


def setup_run_resplit(exp, summary):
    """Experiment.setup_run with one change: the split column is set so that Sherlock1 ses-11
    run 2 is val, ses-12 run 2 is test and every other selected run is train."""
    import yaml

    config_path = Path(exp.infra.folder) / "config.yaml"
    if not config_path.exists():
        os.makedirs(exp.infra.folder, exist_ok=True)
        with open(config_path, "w") as f:
            yaml.dump(exp.model_dump(), f, indent=4, default_flow_style=False)
    events = exp.data.get_events()
    is_s1 = events.task.astype(str) == "Sherlock1"
    val = is_s1 & (events.session.astype(str) == "11") & (events.run.astype(str) == "2")
    test = is_s1 & (events.session.astype(str) == "12") & (events.run.astype(str) == "2")
    has = events.split.notna()
    before = events.loc[has].groupby("split").timeline.nunique().to_dict()
    events.loc[has, "split"] = "train"
    events.loc[has & val, "split"] = "val"
    events.loc[has & test, "split"] = "test"
    after = events.loc[has].groupby("split").timeline.nunique().to_dict()
    words = events.loc[events.type == "Word"].groupby("split").size().to_dict()
    log(f"re-split timelines: pnpl {before} -> {after}; words {words}")
    assert after.get("val") == 1 and after.get("test") == 1, after
    summary["resplit"] = {"timelines_pnpl": before, "timelines": after, "words": words,
                          "n_events": int(len(events))}
    log(f"events ready; RSS main {rss_gb():.2f} GB")
    return exp.data.get_loaders(events)


def slim_segments(loaders, summary):
    """Memory only: each neuralset Segment keeps a DataFrame slice of all events in its 3 s window
    plus their Event objects (~30 KB/segment; ~25 GB for 780k words, copied again by forked
    workers). The features only read the Meg event (neuro, subject_id, channel_positions) and the
    trigger (text feature, aggregation='trigger'), and the repo code reads trigger keys. Keep exactly
    that: one shared Meg event per recording, a trimmed trigger dict, no DataFrame. Verified by
    recomputing sample items before/after (must be identical)."""
    import gc

    import pandas as pd
    import torch
    import neuralset as ns

    word_fields = set(ns.events.Word.model_fields)
    keys = word_fields | {"type", "sequence_id", "subject", "split", "word_idx"}
    dsets = [loaders["train"].dataset] + [ld.dataset for ld in loaders["val"] + loaders["test"]]
    for ds in dsets:  # feature check: everything except the trigger feature reads only Meg events
        for name, f in ds.features.items():
            if getattr(f, "aggregation", None) != "trigger":
                assert {c.__name__ for c in f._event_types_helper.classes} <= {"Meg"}, name
    probe = {}
    for di, ds in enumerate(dsets):
        n = len(ds.segments)
        for i in sorted({0, n // 3, n // 2, n - 1}):
            probe[(di, i)] = {k: v.clone() for k, v in ds[i].data.items()}
    gc.collect()
    rss0 = rss_gb()
    empty = pd.DataFrame()
    megs = {}
    n_seg = 0
    for ds in dsets:
        for seg in ds.segments:
            m = [e for e in seg.event_list if type(e).__name__ == "Meg"]
            assert len(m) == 1, f"expected one Meg event per segment, got {len(m)}"
            key = (m[0].timeline, str(m[0].filepath))
            meg = megs.setdefault(key, m[0])
            seg._event_list = [meg]
            seg.events = empty
            seg._trigger = {k: v for k, v in dict(seg._trigger).items() if k in keys}
            n_seg += 1
    gc.collect()
    for (di, i), ref in probe.items():
        new = dsets[di][i].data
        for k, v in ref.items():
            assert torch.equal(v, new[k]), f"slimming changed item {i} of dataset {di}, key {k}"
    rss1 = rss_gb()
    log(f"slimmed {n_seg} segments ({len(megs)} recordings): RSS main {rss0:.2f} -> {rss1:.2f} GB; "
        f"{len(probe)} probe items identical")
    summary["slim_segments"] = {"n": n_seg, "rss_before_gb": rss0, "rss_after_gb": rss1,
                                "probe_items_identical": len(probe)}


def add_trunc_aug(ds, freq):
    """Holdout-like truncation for training items (in-place class swap of the train dataset)."""
    import torch

    avail = torch.tensor(HOLDOUT_SENTENCE_AVAIL_S, dtype=torch.float64)
    base = type(ds)

    class TruncAug(base):
        def __getitem__(self, idx):
            item = super().__getitem__(idx)
            # torch RNG: DataLoader seeds it per worker (numpy would be identical across forks)
            if float(torch.rand(())) < TRUNC_AUG_P:
                a = float(avail[int(torch.randint(len(avail), ()))])
                n_keep = int(round(a * freq))
                x = item.data["neuro"]  # [1, C, T], fresh tensor from Meg._get
                if n_keep < x.shape[-1]:
                    x[..., n_keep:] = 0.0
            return item

    ds.__class__ = TruncAug
    log(f"TRUNC_AUG on: p={TRUNC_AUG_P}, {len(avail)} holdout avail values, "
        f"median {float(avail.median()):.3f}s, at {freq} Hz")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(summary):
    log(f"python {sys.version.split()[0]} | smoke={SMOKE} | temp={TEMP} | out={OUT}")
    if shutil.which("nvidia-smi"):
        run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])
    du = shutil.disk_usage(TEMP)
    log(f"disk free at {TEMP}: {du.free / 1e9:.1f} GB (needs ~25 GB: data 4.5, T5 3, 2 ckpts x 7.3)")
    if not SKIP_PIP:
        pip_install()
    set_env()
    extract_code()

    import multiprocessing as mp

    # DataLoader workers must fork (the dataset holds the T5 model, which cannot be
    # pickled). 'fork' is the Linux default up to Python 3.13; 3.14 switched to forkserver.
    mp.set_start_method("fork", force=True)

    import torch
    import yaml

    import sentence_decoding.main as sd_main
    from neuralset.infra import ConfDict
    from neuraltrain.utils import update_config
    from sentence_decoding.grids import libribrain100 as G

    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"cpus={os.cpu_count()}")

    # ---- the grid point exactly as run_grid builds it ---------------------------
    params = {"data.query": G.grid["data.query"][0]}
    config = update_config(G.updated_config, params)
    job_name = ConfDict(params).to_uid()
    folder = Path(config["infra"]["folder"]) / G.GRID_NAME / job_name
    config = ConfDict(config)
    # ---- infra-only overrides ---------------------------------------------------
    n_workers = min(int(config["data.num_workers"]), os.cpu_count() or 1)
    overrides = {
        "infra.folder": str(folder),
        "infra.cluster": None,
        "infra.workdir": None,  # code-copy for slurm; refers to a missing 'projects' dir
        "use_wandb": False,
        "data.num_workers": n_workers,
    }
    if SMOKE:
        overrides.update({
            "data.query": (
                "subject == 'LibriBrain100/0' and task == 'Sherlock1' and ("
                "(session == '10' and run == '1') or (session == '11' and run == '2') "
                "or (session == '12' and run == '2'))"
            ),
            "trainer_config.n_epochs": 1,
            "data.num_workers": min(2, n_workers),
        })
        if os.environ.get("DASCOLI_SMOKE_TEXT_MODEL"):
            overrides["data.feature.model_name"] = os.environ["DASCOLI_SMOKE_TEXT_MODEL"]
        if os.environ.get("DASCOLI_SMOKE_N_SUBJECTS"):  # full model (608M params) OOMs a CPU box
            overrides["brain_model_config.n_subjects"] = int(os.environ["DASCOLI_SMOKE_N_SUBJECTS"])
    if ALL_SUB0:
        tag = "all_sub0" + ("_truncaug" if TRUNC_AUG else "")
        folder = Path(config["infra"]["folder"]) / G.GRID_NAME / tag
        overrides["infra.folder"] = str(folder)
        overrides["data.query"] = "subject == 'LibriBrain100/0'"
    if QUERY_OVERRIDE:
        overrides["data.query"] = QUERY_OVERRIDE
    if N_SUBJECTS:
        overrides["brain_model_config.n_subjects"] = int(N_SUBJECTS)
    if N_EPOCHS:
        overrides["trainer_config.n_epochs"] = int(N_EPOCHS)
    if NUM_WORKERS:
        overrides["data.num_workers"] = int(NUM_WORKERS)
    summary["run_mode"] = {"all_sub0": ALL_SUB0, "trunc_aug": TRUNC_AUG,
                           "trunc_aug_p": TRUNC_AUG_P if TRUNC_AUG else None,
                           "max_train_hours": MAX_TRAIN_HOURS,
                           "limit_train_batches": LIMIT_TRAIN_BATCHES or None}
    config.update(overrides)
    summary["infra_overrides"] = {k: str(v) for k, v in overrides.items()}
    summary["job_folder"] = str(folder)
    log(f"overrides: {overrides}")

    exp = sd_main.Experiment(**config)
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)

    monitor = exp.trainer_config.monitor
    history_path = OUT / "metrics_history.jsonl"
    sd_main.pl, history = make_trainer_proxy(folder, history_path, monitor)

    # ---- body of Experiment.run (called directly instead of through exca) --------
    t = time.time()
    log("setup_run: events, MEG preprocessing, T5 embeddings, loaders ...")
    if ALL_SUB0:
        loaders = setup_run_resplit(exp, summary)
        slim_segments(loaders, summary)
    else:
        loaders = exp.setup_run()
    if TRUNC_AUG:
        add_trunc_aug(loaders["train"].dataset, float(exp.data.neuro.frequency))
    summary["prepare_s"] = round(time.time() - t, 1)
    summary["rss_after_setup_gb"] = rss_tree_gb()
    log(f"setup done; RSS main {rss_gb():.2f} GB")
    for split in ["train", "val", "test"]:
        ld = loaders[split] if split == "train" else loaders[split][0]
        log(f"{split}: {len(ld.dataset)} segments, {len(ld)} batches")
        summary[f"n_{split}_segments"] = len(ld.dataset)

    t = time.time()
    log("fit ...")
    exp.fit(loaders["train"], loaders["val"])
    summary["train_s"] = round(time.time() - t, 1)
    summary["n_params"] = getattr(history, "n_params", None)
    summary["gpu_peak_alloc_reserved_gb"] = getattr(history, "gpu_peak", None)
    summary["rss_after_fit_gb"] = rss_tree_gb()
    trainer = exp._trainer
    ckpt_cb = trainer.checkpoint_callback
    best_path = ckpt_cb.best_model_path if ckpt_cb else ""
    summary["best_ckpt"] = best_path
    summary["best_monitor_score"] = (
        float(ckpt_cb.best_model_score) if ckpt_cb and ckpt_cb.best_model_score is not None else None
    )
    summary["epochs_run"] = int(trainer.current_epoch)
    if best_path and Path(best_path).exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False, mmap=True)
        summary["best_epoch"] = int(ck.get("epoch", -1))
        summary["best_global_step"] = int(ck.get("global_step", -1))
        if SAVE_BEST_WEIGHTS:
            # drop never-initialised lazy params (time_agg_out.Ua: an unused LazyLinear) so the
            # file is a plain fp32 tensor dict loadable with weights_only=True
            lazy = torch.nn.parameter.UninitializedTensorMixin
            sd = {k: (v.float() if v.is_floating_point() else v)
                  for k, v in ck["state_dict"].items() if not isinstance(v, lazy)}
            summary["best_state_dict_dropped_uninitialized"] = [
                k for k, v in ck["state_dict"].items() if isinstance(v, lazy)]
            torch.save(sd, OUT / "best_state_dict.pt")
            summary["best_state_dict"] = str(OUT / "best_state_dict.pt")
            summary["best_state_dict_mb"] = round((OUT / "best_state_dict.pt").stat().st_size / 1e6, 1)
            del sd
        del ck
    log(f"fit done in {summary['train_s']:.0f}s; best={best_path} epoch={summary.get('best_epoch')} "
        f"score={summary['best_monitor_score']}")

    # ---- test on best checkpoint (= Experiment.test) ----------------------------
    history.stage_tag = "test_best"
    t = time.time()
    # weights_only=False: own checkpoint; torch>=2.6 default refuses its pickled objects
    test_res = trainer.test(exp._brain_module, dataloaders=loaders["test"], ckpt_path="best",
                            weights_only=False)
    summary["test_s"] = round(time.time() - t, 1)
    summary["test_metrics"] = {k: float(v) for k, v in (test_res[0] if test_res else {}).items()}

    # ---- extra: re-validate best checkpoint so val retrieval outputs are from it ---
    ro = folder / "retrieval_outputs"
    if (ro / "val_0.pt").exists():
        shutil.copy(ro / "val_0.pt", ro / "val_0_lastepoch.pt")
    history.stage_tag = "val_best"
    val_res = trainer.validate(exp._brain_module, dataloaders=loaders["val"], ckpt_path="best",
                               weights_only=False)
    summary["val_metrics_best"] = {k: float(v) for k, v in (val_res[0] if val_res else {}).items()}

    vocab = config["retrieval_vocabularies"]["libribrain50"]
    for split in ["val", "test"]:
        pt = ro / f"{split}_0.pt"
        if pt.exists():
            summary[f"{split}_word_export"] = export_word_scores(pt, vocab, str(OUT / split))

    def pick(d, key):
        for k, v in d.items():
            if k == key or k.startswith(key):
                return v
        return None

    key10 = "retrieval_acc10_vocab=libribrain50_macro_0"
    key1 = "retrieval_acc1_vocab=libribrain50_macro_0"
    summary["val_acc10"] = pick(summary["val_metrics_best"], "val_" + key10)
    summary["val_acc1"] = pick(summary["val_metrics_best"], "val_" + key1)
    summary["test_acc10"] = pick(summary["test_metrics"], "test_" + key10)
    summary["test_acc1"] = pick(summary["test_metrics"], "test_" + key1)
    summary["status"] = "ok"  # training/test/export done; the extras below have their own status

    # ---- extras: raw-MEG inference path, known-answer check, truncation, holdout ----
    t = time.time()
    try:
        run_extras(exp, loaders, config, best_path, folder, summary)
    except BaseException as e:  # noqa  (never lose the training results)
        summary.setdefault("extras_errors", []).append(f"run_extras: {e!r}")
        print(traceback.format_exc(), flush=True)
        log(f"EXTRAS_FAILED {e!r}")
    summary["extras_s"] = round(time.time() - t, 1)
    return folder


def collect(folder, summary):
    if folder is None or not Path(folder).exists():
        return
    folder = Path(folder)
    dst = OUT / "run_folder"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["config.yaml", "retrieval_outputs", "decoded_sentences", "csv_logs"]:
        src = folder / name
        try:
            if src.is_dir():
                shutil.copytree(src, dst / name, dirs_exist_ok=True)
            elif src.exists():
                shutil.copy(src, dst / name)
        except Exception as e:  # keep going
            print(f"copy {src} failed: {e}")


if __name__ == "__main__":
    summary = {"status": "failed", "smoke": SMOKE}
    folder = None
    try:
        folder = main(summary)
    except BaseException as e:  # noqa
        summary["error"] = repr(e)
        summary["traceback"] = traceback.format_exc()
        print(traceback.format_exc(), flush=True)
        log(f"REF_FAILED {e!r}")
        if folder is None:
            folder = summary.get("job_folder")
    finally:
        summary["total_s"] = round(time.time() - T0, 1)
        try:
            collect(folder, summary)
        except Exception:
            print(traceback.format_exc())
        with open(OUT / "ref_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(json.dumps({k: v for k, v in summary.items() if k != "traceback"}, indent=1,
                         default=str)[:6000], flush=True)
        ic = summary.get("inference_check", {})
        vt = summary.get("val_trunc", {})
        print(
            f"REF_DONE val_acc10={summary.get('val_acc10')} test_acc10={summary.get('test_acc10')} "
            f"val_acc1={summary.get('val_acc1')} test_acc1={summary.get('test_acc1')} "
            f"best_epoch={summary.get('best_epoch')} train_h={summary.get('train_s', 0) / 3600:.2f} "
            f"inf_check={ic.get('status', 'not_run')} "
            f"inf_acc10={ic.get('acc10_reproduced')} "
            f"val_acc10_full={vt.get('full', {}).get('acc10_macro_present')} "
            f"val_acc10_sentstart={vt.get('sentstart', {}).get('acc10_macro_present')} "
            f"val_acc10_isolated={vt.get('isolated', {}).get('acc10_macro_present')} "
            f"holdout_rows={summary.get('holdout', {}).get('n_rows')} "
            f"extras_errors={len(summary.get('extras_errors', []))} "
            f"status={summary['status']}",
            flush=True,
        )
