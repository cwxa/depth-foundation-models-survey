"""配对 bootstrap：为关键对比给出 95% 置信区间。

每一对模型都在同一批图像上评测，故按图像配对重采样（paired bootstrap），
统计量取逐图 AbsRel 的均值差。若 CI 不含 0，则该差距不是噪声。
"""
import csv
import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
N_BOOT = 10000
SEED = 0


def load(model):
    p = os.path.join(RES, "per_image_%s.csv" % model)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf8") as f:
        return {r["key"]: float(r["p2_absrel"]) for r in csv.DictReader(f)}


def paired(a, b, label):
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    x = np.array([a[k] for k in keys])
    y = np.array([b[k] for k in keys])
    d = x - y
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rel = (x.mean() - y.mean()) / y.mean() * 100
    out = {
        "pair": label,
        "n": len(keys),
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "delta": float(d.mean()),
        "delta_pct": float(rel),
        "ci95": [float(lo), float(hi)],
        "excludes_zero": bool(lo > 0 or hi < 0),
    }
    print("%-28s n=%3d  %.4f vs %.4f  Δ=%+.4f (%+.1f%%)  CI95=[%+.4f, %+.4f]  %s"
          % (label, out["n"], out["mean_a"], out["mean_b"], out["delta"],
             rel, lo, hi, "显著" if out["excludes_zero"] else "含 0"))
    return out


def main():
    m = {k: load(k) for k in ("midas", "da2", "da3", "da2s")}
    res = []
    if m["da2"] and m["da2s"]:
        res.append(paired(m["da2s"], m["da2"], "容量 ×4 (Small→Base)"))
    if m["midas"] and m["da2"]:
        res.append(paired(m["midas"], m["da2"], "范式 (MiDaS→DA-V2)"))
    if m["da3"] and m["da2"]:
        res.append(paired(m["da3"], m["da2"], "代际 (DA-V3→DA-V2)"))
    res = [r for r in res if r]
    with open(os.path.join(RES, "bootstrap_ci.json"), "w", encoding="utf8") as f:
        json.dump({"n_boot": N_BOOT, "seed": SEED, "results": res}, f, indent=2, ensure_ascii=False)
    print("\nwrote results/bootstrap_ci.json")


if __name__ == "__main__":
    main()
