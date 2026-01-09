import numpy as np
import pandas as pd
import os

OUT_DIR = r"C:\Users\chibi\卒論＆学会発表\output"
IN_WIDE = os.path.join(OUT_DIR, "drug_wide.csv")

OUT_P2_DRUG = os.path.join(OUT_DIR, "phase2_drug_step_metrics.csv")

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

def find_max_jump_prices(y):
    """最大ジャンプの前後の金額を返す"""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 2:
        return np.nan, np.nan
    idx = np.argmax(np.abs(np.diff(y)))
    return float(y[idx]), float(y[idx + 1])

rows = []

for (rid, abbr), g in df.groupby(["regimen_id", "abbr"]):
    g = g.sort_values("BSA")
    
    # 先発：価格データがNaNの行を除外
    g_senpatsu = g[g["月額金額_先発"].notna()].copy()
    bsa_senpatsu = g_senpatsu["BSA"].to_numpy()
    y_senpatsu = g_senpatsu["月額金額_先発"].to_numpy()
    
    # 後発：価格データがNaNの行を除外
    g_kohatsu = g[g["月額金額_後発"].notna()].copy()
    bsa_kohatsu = g_kohatsu["BSA"].to_numpy()
    y_kohatsu = g_kohatsu["月額金額_後発"].to_numpy()

    # 最大ジャンプの前後金額を取得
    jump_before_s, jump_after_s = find_max_jump_prices(y_senpatsu)
    jump_before_k, jump_after_k = find_max_jump_prices(y_kohatsu)

    rows.append({
        "regimen_id": rid,
        "abbr": abbr,
        "段差数_先発": step_count(y_senpatsu),
        "|最大ジャンプ幅|_先発": max_jump(y_senpatsu),
        "最大ジャンプ_BSA_先発": find_max_jump_bsa(bsa_senpatsu, y_senpatsu),
        "最大ジャンプ_前金額_先発": jump_before_s,
        "最大ジャンプ_後金額_先発": jump_after_s,
        "金額レンジ_先発": float(np.nanmax(y_senpatsu) - np.nanmin(y_senpatsu)) if len(y_senpatsu) > 0 else 0.0,
        "段差数_後発": step_count(y_kohatsu),
        "|最大ジャンプ幅|_後発": max_jump(y_kohatsu),
        "最大ジャンプ_BSA_後発": find_max_jump_bsa(bsa_kohatsu, y_kohatsu),
        "最大ジャンプ_前金額_後発": jump_before_k,
        "最大ジャンプ_後金額_後発": jump_after_k,
        "金額レンジ_後発": float(np.nanmax(y_kohatsu) - np.nanmin(y_kohatsu)) if len(y_kohatsu) > 0 else 0.0
    })

p2_drug = pd.DataFrame(rows)
p2_drug.to_csv(OUT_P2_DRUG, index=False, encoding="utf-8-sig")

print("Saved:", OUT_P2_DRUG, "rows:", len(p2_drug))
