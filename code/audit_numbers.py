# -*- coding: utf-8 -*-
"""一致性核对：从原始结果精确重算文中所有派生数字。"""
import json
import os

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
S = json.load(open(os.path.join(RES, "summary.json"), encoding="utf8"))
E = json.load(open(os.path.join(RES, "efficiency.json"), encoding="utf8"))
B = json.load(open(os.path.join(RES, "bootstrap_ci.json"), encoding="utf8"))
D = json.load(open(os.path.join(RES, "alignment_decomp.json"), encoding="utf8"))

print("=" * 72)
print("一、主结果（协议 P2，654 张）")
print("=" * 72)
for m in ("midas", "da2s", "da2", "da3"):
    if m in S:
        r = S[m]
        print("%-6s n=%3d  AbsRel=%.4f  RMSE=%.4f  d1=%.4f" %
              (m, r["n"], r["p2_absrel"], r["p2_rmse"], r["p2_d1"]))

print()
print("=" * 72)
print("二、文中派生数字（精确值 → 文中写法是否吻合）")
print("=" * 72)
a_m, a_2, a_3, a_s = (S["midas"]["p2_absrel"], S["da2"]["p2_absrel"],
                      S["da3"]["p2_absrel"], S["da2s"]["p2_absrel"])
print("范式改善  (MiDaS→DA-V2)      : %.4f%%   → 文中“42.8%%”" % ((a_m - a_2) / a_m * 100))
print("容量改善  (Small→Base)       : %.4f%%   → 文中“7.0%%”" % ((a_s - a_2) / a_s * 100))
print("参数下降  (Base vs MiDaS)    : %.4f%%   → 文中“21%%”" % ((a_2 - a_m) / a_m * 100))
print("容量轴 参数增幅 (Small→Base) : %.4f%%   → 文中“4 倍”" % ((97.5 - 24.8) / 24.8 * 100))
print("MiDaS 高于 DA-V2             : %.4f%%   → 文中“74.8%%”" % ((a_m / a_2 - 1) * 100))
print("DA-V3 高于 DA-V2             : %.4f%%   → 文中“27.8%%”" % ((a_3 / a_2 - 1) * 100))
print("d1 提升 (MiDaS→DA-V2)        : %.4f pp → 文中“5.8 个百分点”" %
      ((S["da2"]["p2_d1"] - S["midas"]["p2_d1"]) * 100))
print("d1 提升 (Small→Base)         : %.4f pp → 文中“0.38 个百分点”" %
      ((S["da2"]["p2_d1"] - S["da2s"]["p2_d1"]) * 100))

print()
print("=" * 72)
print("三、协议敏感性（P1 / P2）")
print("=" * 72)
for m in ("midas", "da2", "da3"):
    p1, p2 = S[m]["p1_absrel"], S[m]["p2_absrel"]
    print("%-6s P1=%.4f  P2=%.4f  倍数=%.2f  → 文中引用" % (m, p1, p2, p1 / p2))
print("P2 下最大极差: %.4f  → 文中“0.043”" % (max(a_m, a_2, a_3) - min(a_m, a_2, a_3)))

print()
print("=" * 72)
print("四、对齐自由度分解（S0 / S1 / S2 / S3）")
print("=" * 72)
by = {}
for r in D:
    by.setdefault(r["mode"], {})[r["model"]] = r["absrel"]
for mode in sorted(by):
    print("%-4s %s" % (mode, {k: round(v, 4) for k, v in by[mode].items()}))
if "S2" not in by:
    print("!! 注意：数据中没有 S2（只估偏移）的记录")

print()
print("=" * 72)
print("五、效率与选型判据")
print("=" * 72)
for m in ("midas", "da2", "da3", "da2s"):
    if m in E:
        e = E[m]
        print("%-6s params=%.1fM  latency=%.4fs  fps=%.2f  mem=%.0fMB" %
              (m, e.get("params_m", 0), e.get("latency_s", 0), e.get("fps", 0), e.get("peak_mem_mb", 0)))
if "da3" in E and "da2" in E:
    dp = (E["da3"]["params_m"] / E["da2"]["params_m"] - 1) * 100
    dl = (1 - E["da3"]["latency_s"] / E["da2"]["latency_s"]) * 100
    print("DA-V3 vs DA-V2: 参数 %+.1f%%   时延 %+.1f%%  → 文中“+39%% / -44%%”" % (dp, -dl))

print()
print("=" * 72)
print("六、Bootstrap 效应量比")
print("=" * 72)
r = {x["pair"]: x for x in B["results"]}
for k, v in r.items():
    print("%-24s Δ=%+.4f  CI=[%+.4f,%+.4f]  相对=%.1f%%" %
          (k, v["delta"], v["ci95"][0], v["ci95"][1], v["delta_pct"]))
cap = [v for k, v in r.items() if "容量" in k]
par = [v for k, v in r.items() if "范式" in k]
if cap and par:
    print("效应量比（绝对差）: %.2f ×  → 文中“9.8 倍”" % (par[0]["delta"] / cap[0]["delta"]))
