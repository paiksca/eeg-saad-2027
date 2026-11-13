"""Rank rules in a rules_*.json by H4 (mean H over the held-out datasets except DTU). Usage: summ.py <json> [top]"""
import json, sys
import numpy as np
rows = json.load(open(sys.argv[1]))
top = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ds4 = ["AVGCAAD2024", "KUL2016", "KUL_AAD_UltraHD2021", "USTC2026"]
for r in rows:
    r["H4"] = np.mean([r[d][2] for d in ds4 if d in r])
    r["A4"] = np.mean([r[d][0] for d in ds4 if d in r])
    r["L4"] = np.mean([r[d][1] for d in ds4 if d in r])
for r in sorted(rows, key=lambda r: -r["H4"])[:top]:
    print(f'{r["rule"]:32s} H4 {r["H4"]:.4f} A4 {r["A4"]:.4f} L4 {r["L4"]:.4f} | ' + " ".join(f'{d[:4]} {r[d][2]:.3f}' for d in ds4 if d in r) + (f' | DTU {r["DTU2018"][2]:.3f}' if "DTU2018" in r else ""))
