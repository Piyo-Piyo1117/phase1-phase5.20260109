import numpy as np
import pandas as pd
import os

OUT_DIR = r"C:\Users\chibi\卒論＆学会発表\output"
IN_WIDE = os.path.join(OUT_DIR, "drug_wide.csv")

OUT_P2_REGIMEN = os.path.join(OUT_DIR, "phase2_regimen_step_metrics.csv")

df = pd.read_csv(IN_WIDE)

def step_count(y):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    return int(np.sum(np.diff(y) != 0)) if len(y) > 1 else 0

def max_jump(y):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    return float(np.max(np.abs(np.diff(y)))) if len(y) > 1 else 0.0

def find_max_jump_bsa(bsa, y):
    bsa = np.asarray(bsa)
    y = np.asarray(y)
    if len(y) < 2:
        return np.nan
    idx = np.argmax(np.abs(np.diff(y)))
    return float(bsa[idx + 1])

# regimen_id × BSA で月額金額を合算
reg = (
    df.groupby(["regimen_id", "BSA"], as_index=False)
      .agg({"月額金額_先発": "sum", "月額金額_後発": "sum"})
)

rows = []

for rid, g in reg.groupby("regimen_id"):
    g = g.sort_values("BSA")
    
    # 先発：価格データがNaNの行を除外
    g_senpatsu = g[g["月額金額_先発"].notna()].copy()
    bsa_senpatsu = g_senpatsu["BSA"].to_numpy()
    y_senpatsu = g_senpatsu["月額金額_先発"].to_numpy()
    
    # 後発：価格データがNaNの行を除外
    g_kohatsu = g[g["月額金額_後発"].notna()].copy()
    bsa_kohatsu = g_kohatsu["BSA"].to_numpy()
    y_kohatsu = g_kohatsu["月額金額_後発"].to_numpy()

    rows.append({
        "regimen_id": rid,
        "段差数_先発": step_count(y_senpatsu),
        "|最大ジャンプ幅|_先発": max_jump(y_senpatsu),
        "最大ジャンプ_BSA_先発": find_max_jump_bsa(bsa_senpatsu, y_senpatsu),
        "金額レンジ_先発": float(np.nanmax(y_senpatsu) - np.nanmin(y_senpatsu)) if len(y_senpatsu) > 0 else 0.0,
        "段差数_後発": step_count(y_kohatsu),
        "|最大ジャンプ幅|_後発": max_jump(y_kohatsu),
        "最大ジャンプ_BSA_後発": find_max_jump_bsa(bsa_kohatsu, y_kohatsu),
        "金額レンジ_後発": float(np.nanmax(y_kohatsu) - np.nanmin(y_kohatsu)) if len(y_kohatsu) > 0 else 0.0
    })

p2_reg = pd.DataFrame(rows)
p2_reg.to_csv(OUT_P2_REGIMEN, index=False, encoding="utf-8-sig")

print("Saved:", OUT_P2_REGIMEN, "rows:", len(p2_reg))
