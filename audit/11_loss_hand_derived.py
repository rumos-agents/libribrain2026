"""Independent, hand-derived (not just algebraically-equivalent-formula) checks of lb.train.weighted_loss
and freq_weights, using fixed logits chosen so every probability and loss term is an exact, by-hand
fraction -- not checks.py's approach (which cross-checks against an alternative general formula on
random logits). If these hand-computed numbers match, the implementation is correct on a case anyone
can verify with a calculator.
"""
import math
import sys

import numpy as np
import torch

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.train import weighted_loss, freq_weights  # noqa: E402


def check_weighted_loss_by_hand():
    # V = 55: columns 0..49 are "the 50", columns 50..54 are "other". Logits: 0 at columns {0, 52, 53},
    # -100 (~0 probability) everywhere else -> softmax puts exactly 1/3 on columns 0, 52, 53 each.
    V = 55
    big_neg = -100.0
    row = torch.full((V,), big_neg)
    row[0] = 0.0
    row[52] = 0.0
    row[53] = 0.0
    logits = torch.stack([row.clone(), row.clone()])  # two identical rows, different targets below

    y = torch.tensor([0, 53])            # example A: competition word (col 0); example B: "other" word (col 53)
    v50 = torch.tensor([0, -1])          # A is competition class 0; B is not one of the 50
    w50 = torch.ones(50)                 # no frequency weighting for this check
    alpha = 1.0

    loss, ce_v, ce51 = weighted_loss(logits, y, v50, alpha, w50, label_smoothing=0.0)

    log3 = math.log(3.0)
    # Example A: CE_V = -log(1/3) = log3. CE_51: target is competition col 0 -> -log p[0] = log3 too.
    lossA_expected = log3 + alpha * log3
    # Example B: CE_V = -log(p[53]) = -log(1/3) = log3.
    #            CE_51: target "other" -> -log(sum_{50..54} p) = -log(p50+p51+p52+p53+p54)
    #                                    = -log(0 + 0 + 1/3 + 1/3 + 0) = -log(2/3) = log(3/2)
    lossB_expected = log3 + alpha * math.log(1.5)
    expected_mean = (lossA_expected + lossB_expected) / 2

    print(f"hand-derived per-example losses: A={lossA_expected:.6f} (expect CE_V=CE51=log3={log3:.6f}), "
          f"B={lossB_expected:.6f} (expect CE_V=log3, CE51=log(1.5)={math.log(1.5):.6f})")
    print(f"weighted_loss(): loss={loss.item():.6f} (expected mean {expected_mean:.6f}), "
          f"ce_v(mean)={ce_v.item():.6f} (expected {log3:.6f}), ce51(mean)={ce51.item():.6f} "
          f"(expected {(log3 + math.log(1.5))/2:.6f})")
    assert abs(loss.item() - expected_mean) < 1e-4, (loss.item(), expected_mean)
    assert abs(ce_v.item() - log3) < 1e-4
    assert abs(ce51.item() - (log3 + math.log(1.5)) / 2) < 1e-4
    print("weighted_loss matches the fully hand-derived values.\n")

    # per-class weight actually multiplies the right example: give class 0 weight 10, keep class -1 (not
    # in 50) at weight 1 implicitly -- the loss for example A should scale by exactly 10, B unaffected.
    w50_boost = torch.ones(50)
    w50_boost[0] = 10.0
    loss_boost, _, _ = weighted_loss(logits, y, v50, alpha, w50_boost, label_smoothing=0.0)
    expected_boost = (10 * lossA_expected + lossB_expected) / 2
    print(f"per-class weight=10 on class 0: loss={loss_boost.item():.6f} (expected {expected_boost:.6f})")
    assert abs(loss_boost.item() - expected_boost) < 1e-4
    print("per-class weighting applies to exactly the intended example.\n")


def check_freq_weights_by_hand():
    freq = np.array([1.0, 3.0, 6.0])
    w = freq_weights(freq, beta=1.0)
    # w_raw = freq^-1 = [1, 1/3, 1/6]; freq*w_raw = [1,1,1] sum=3; rescale by sum(freq)/3 = 10/3
    expected = np.array([1.0, 1 / 3, 1 / 6]) * (freq.sum() / 3.0)
    print(f"freq_weights([1,3,6], beta=1) = {w} (hand-derived expected {expected})")
    assert np.allclose(w, expected, atol=1e-10)
    assert np.isclose((freq * w).sum(), freq.sum())
    print("freq_weights matches the hand-derived values and preserves total mass.\n")

    # beta=0.5: w_raw = freq^-0.5
    w_half = freq_weights(freq, beta=0.5)
    w_raw = freq ** -0.5
    expected_half = w_raw * freq.sum() / (freq * w_raw).sum()
    assert np.allclose(w_half, expected_half, atol=1e-10)
    print(f"freq_weights([1,3,6], beta=0.5) = {w_half} matches hand formula.\n")


if __name__ == "__main__":
    check_weighted_loss_by_hand()
    check_freq_weights_by_hand()
    print("ALL HAND-DERIVED LOSS CHECKS PASSED")
