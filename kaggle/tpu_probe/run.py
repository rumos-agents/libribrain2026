"""TPU feasibility probe (Kaggle Tpu1VmV38): installed frameworks, host size, and the step time of a model the size
of our ViT1D (conv stem 306->384 stride 8, 8-layer d384 transformer, 2001-way head) under torch_xla, fixed shapes.
Prints PROBE_DONE at the end. Guarded to ~15 min."""
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


log("python", sys.version.split()[0], "cpus", os.cpu_count())
try:
    mem = open("/proc/meminfo").read().split("\n")[0]
    log("mem", mem)
except Exception as e:
    log("mem ?", e)
log("disk /kaggle/working free GB", round(shutil.disk_usage("/kaggle/working").free / 1e9, 1) if os.path.exists("/kaggle/working") else "n/a")
log("env TPU/XLA vars:", {k: v for k, v in os.environ.items() if any(t in k for t in ("TPU", "XLA", "PJRT", "ACCEL"))})
log("/dev accel/vfio:", [d for d in os.listdir("/dev") if d.startswith(("accel", "vfio"))])
try:
    import jax
    log("jax devices:", jax.devices())
except Exception as e:
    log("jax devices: n/a", type(e).__name__, str(e)[:150])
for mod in ("torch", "torch_xla", "jax", "tensorflow", "lightning"):
    try:
        m = __import__(mod)
        log(mod, getattr(m, "__version__", "?"))
    except Exception as e:
        log(mod, "NOT AVAILABLE:", type(e).__name__, str(e)[:120])
log(subprocess.run("pip list 2>/dev/null | grep -i -E 'torch|xla|jax|libtpu'", shell=True, capture_output=True, text=True).stdout)

try:
    import torch
    import torch.nn as nn
    import torch_xla.core.xla_model as xm
    dev = xm.xla_device()
    log("xla device", dev, "devices:", xm.get_xla_supported_devices() if hasattr(xm, "get_xla_supported_devices") else "?")

    class Probe(nn.Module):
        def __init__(self, d=384):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv1d(306, 256, 7, 2, 3), nn.GELU(), nn.Conv1d(256, 256, 5, 2, 2), nn.GELU(),
                                      nn.Conv1d(256, d, 5, 2, 2), nn.GELU())
            enc = nn.TransformerEncoderLayer(d, 6, 4 * d, 0.1, activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, 8, enable_nested_tensor=False)
            self.q = nn.Parameter(torch.zeros(16, d))
            self.head = nn.Linear(d, 2001)

        def forward(self, x):
            h = self.stem(x).transpose(1, 2)
            z = self.enc(torch.cat([h, self.q.expand(x.shape[0], -1, -1)], 1))
            return self.head(z[:, -16:])

    m = Probe().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 5e-4)
    x = torch.randn(64, 306, 1500).to(dev)
    y = torch.randint(0, 2001, (64, 16)).to(dev)
    for i in range(25):
        t = time.time()
        with torch.autocast("xla", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(m(x).reshape(-1, 2001).float(), y.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()
        xm.mark_step()
        xm.wait_device_ops()
        if i in (0, 1, 2, 5, 10, 24):
            log(f"step {i}: {time.time() - t:.3f}s loss {loss.item():.3f}")
        if time.time() - T0 > 800:
            break
    # a second shape -> recompilation cost (variable crop length would trigger this)
    x2 = torch.randn(64, 306, 1250).to(dev)
    t = time.time()
    loss = nn.functional.cross_entropy(m(x2).reshape(-1, 2001).float(), y.reshape(-1))
    loss.backward()
    xm.mark_step()
    xm.wait_device_ops()
    log(f"new shape step (compile): {time.time() - t:.3f}s")
except Exception as e:
    import traceback
    traceback.print_exc()
    log("XLA PROBE FAILED", type(e).__name__, str(e)[:300])
log("PROBE_DONE")
