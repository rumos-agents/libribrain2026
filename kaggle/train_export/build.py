"""Bundle lb/ + sessions.json + export_train.py into a single-file Kaggle script kernel (run.py)."""
import base64
import io
import json
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(os.path.join(ROOT, "lb"))):
        if f.endswith(".py"):
            z.write(os.path.join(ROOT, "lb", f), f"lb/{f}")
    z.write(os.path.join(ROOT, "data", "sessions.json"), "sessions.json")
    z.write(os.path.join(ROOT, "data", "sensor_positions_clinical.npy"), "data/sensor_positions_clinical.npy")
    z.write(os.path.join(HERE, "export_train.py"), "export_train.py")
code = (f"PAYLOAD = {base64.b64encode(buf.getvalue()).decode()!r}\n"
        "import base64, io, os, subprocess, sys, zipfile\n"
        "SRC = '/kaggle/temp_lb/src'\nos.makedirs(SRC, exist_ok=True)\n"
        "zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(SRC)\n"
        "r = subprocess.run([sys.executable, 'export_train.py'], cwd=SRC)\nprint('EXIT', r.returncode, flush=True)\n"
        "sys.exit(r.returncode)\n")
os.makedirs(os.path.join(HERE, "bundle"), exist_ok=True)
open(os.path.join(HERE, "bundle", "run.py"), "w").write(code)
json.dump(dict(id="rumoschilling/libribrain-train-export", title="libribrain train export", code_file="run.py",
               language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
               machine_shape="NvidiaTeslaT4", dataset_sources=["rumoschilling/libribrain-ckpt17"],
               competition_sources=[], kernel_sources=[]),
          open(os.path.join(HERE, "bundle", "kernel-metadata.json"), "w"), indent=1)
print("ok")
