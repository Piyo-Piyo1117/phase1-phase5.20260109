import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 日本語フォント設定（文字化け防止）
plt.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Meiryo', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け対策

# ----------------------------
# Paths
# ----------------------------
# OUT_DIR originally pointed to a user-specific path. Use script directory
# as the default OUT_DIR so the script can run in this workspace without
# permission issues.
OUT_DIR = os.path.abspath(os.path.dirname(__file__))
P2_DRUG = os.path.join(OUT_DIR, "phase2_drug_step_metrics.csv")
IN_WIDE = os.path.join(OUT_DIR, "drug_wide.csv")

CSV_DIR = os.path.join(OUT_DIR, "outlier_annotated_csvs")
FIG_DIR = os.path.join(OUT_DIR, "figs2")
os.makedirs(CSV_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

OUT_CSV = os.path.join(CSV_DIR, "drug_outliers_with_needed_mg.csv")

# ----------------------------
# Load
# ----------------------------
drug = pd.read_csv(P2_DRUG, encoding="utf-8-sig", dtype={"regimen_id": "string"})
det  = pd.read_csv(IN_WIDE, encoding="utf-8-sig", dtype={"regimen_id": "string"})

# numeric cleanup
det["BSA"] = pd.to_numeric(det["BSA"], errors="coerce")
det["calculated_dose_1回"] = pd.to_numeric(det["calculated_dose_1回"], errors="coerce")
det["times"] = pd.to_numeric(det["times"], errors="coerce")
det["cycle_days"] = pd.to_numeric(det["cycle_days"], errors="coerce")

for col in ["段差数_先発", "段差数_後発"]:
    if col in drug.columns:
        drug[col] = pd.to_numeric(drug[col], errors="coerce")

# ----------------------------
# Helpers
# ----------------------------
def p95_outliers(df, col):
    """Return threshold and outlier df by 95 percentile (>= P95)."""
    x = df[col].dropna()
    if len(x) == 0:
        return np.nan, df.iloc[0:0].copy()
    thr = x.quantile(0.95)
    out = df[df[col] >= thr].copy().sort_values(col, ascending=False)
    return float(thr), out

def nearest_row_for_bsa(sub_df, bsa_star):
    """Pick row with nearest BSA to bsa_star."""
    sub_df = sub_df.dropna(subset=["BSA"]).copy()
    if sub_df.empty or pd.isna(bsa_star):
        return None
    i = (sub_df["BSA"] - float(bsa_star)).abs().idxmin()
    return sub_df.loc[i]

def needed_mg_month(row_det):
    """mg/month = dose_per_admin * times * 30/cycle_days"""
    dose = row_det.get("calculated_dose_1回", np.nan)
    times = row_det.get("times", np.nan)
    cd = row_det.get("cycle_days", np.nan)
    if pd.isna(dose) or pd.isna(times) or pd.isna(cd) or cd == 0:
        return np.nan
    return float(dose) * float(times) * (30.0 / float(cd))

# ----------------------------
# Build Phase3 table (P95 only) - 既存CSV形式に統一
# ----------------------------
print("=" * 80)
print("薬剤別外れ値 + 月換算必要量（P95のみ）")
print("=" * 80)

rows = []

for label, is_gen in [("先発", False), ("後発", True)]:
    col_jump = f"|最大ジャンプ幅|_{label}"
    col_bsa  = f"最大ジャンプ_BSA_{label}"
    col_step = f"段差数_{label}"

    thr, out = p95_outliers(drug, col_jump)
    print(f"\n【{label}】P95閾値: {thr:,.0f}円 / 外れ値数: {len(out)}")

    for idx, (_, r) in enumerate(out.iterrows(), 1):
        rid = str(r["regimen_id"])
        abbr = r["abbr"]
        bsa_star = r[col_bsa]
        jump = r[col_jump]
        steps = r[col_step]

        # drug_wideから該当 (rid, abbr) を取り、BSA*近傍の行を取得
        sub = det[(det["regimen_id"] == rid) & (det["abbr"] == abbr)].copy()
        if sub.empty:
            continue

        hit = nearest_row_for_bsa(sub, bsa_star)
        if hit is None:
            continue

        mgm = needed_mg_month(hit)

        # BSA差分を計算
        bsa_actual = float(hit["BSA"]) if pd.notna(hit["BSA"]) else np.nan
        delta_bsa = np.nan
        if pd.notna(bsa_star) and pd.notna(hit["BSA"]):
            delta_bsa = abs(float(hit["BSA"]) - float(bsa_star))
        
        # 1回投与量 = 必要規格サイズ
        dose_per_admin = float(hit["calculated_dose_1回"]) if pd.notna(hit["calculated_dose_1回"]) else np.nan
        times_per_cycle = float(hit["times"]) if pd.notna(hit["times"]) else np.nan
        cycle_days_val = float(hit["cycle_days"]) if pd.notna(hit["cycle_days"]) else np.nan
        
        # 月投与回数 = 投与回数 × (30日/サイクル日数)
        admin_per_month = times_per_cycle * (30.0 / cycle_days_val) if pd.notna(times_per_cycle) and pd.notna(cycle_days_val) and cycle_days_val != 0 else np.nan
        
        rows.append({
            # 基本情報
            "種別": label,
            "順位": idx,
            "薬剤名": abbr,
            "regimen_id": rid,
            "最大ジャンプ幅": float(jump) if pd.notna(jump) else np.nan,
            "最大ジャンプ_BSA": float(bsa_star) if pd.notna(bsa_star) else np.nan,
            "段差数": steps if pd.notna(steps) else np.nan,
            # ラベル別カラム（先発/後発）
            "最大ジャンプ幅_先発": float(jump) if (label == "先発" and pd.notna(jump)) else np.nan,
            "最大ジャンプ幅_後発": float(jump) if (label == "後発" and pd.notna(jump)) else np.nan,
            "最大ジャンプ_BSA_先発": float(bsa_star) if (label == "先発" and pd.notna(bsa_star)) else np.nan,
            "最大ジャンプ_BSA_後発": float(bsa_star) if (label == "後発" and pd.notna(bsa_star)) else np.nan,
            "段差数_先発": steps if (label == "先発" and pd.notna(steps)) else np.nan,
            "段差数_後発": steps if (label == "後発" and pd.notna(steps)) else np.nan,
            
            # ★規格設計に必要な主要指標★
            "必要規格量_1回投与量_mg": dose_per_admin,  # ← これが必要な規格サイズ
            "月投与回数": admin_per_month,  # ← 投与頻度（回/月）
            "月換算必要量_mg": mgm,  # ← 月間総投与量
            
            # 根拠列（説明可能性を担保）
            "BSA_実測値": bsa_actual,
            "BSA_近傍誤差": delta_bsa,
            "BSA_近傍フラグ": "OK" if (pd.isna(delta_bsa) or delta_bsa <= 0.01) else "WARN",
            "投与回数_per_cycle": times_per_cycle,
            "サイクル日数": cycle_days_val,
            
            # 参考情報
            "dose_unit": hit.get("dose_unit", ""),
            "regimen_name": hit.get("regimen_name", ""),
            "がん種": hit.get("がん種", ""),
            "サブタイプ": hit.get("サブタイプ", ""),
        })
        
        if idx <= 10:
            if pd.notna(dose_per_admin) and pd.notna(admin_per_month):
                print(f"  {idx:2d}. {abbr:20s} (ID:{rid}) - 必要規格: {dose_per_admin:.1f}mg/回 ({admin_per_month:.2f}回/月 → 月{mgm:.1f}mg)")
            else:
                print(f"  {idx:2d}. {abbr:20s} (ID:{rid}) - データ不足")

phase3 = pd.DataFrame(rows)

# 保存
phase3.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(f"\n  ✓ 保存: {OUT_CSV} ({len(phase3)}行)")

# ----------------------------
# Create single-sheet (wide) combining 先発 and 後発 into one row
# ----------------------------
OUT_CSV_WIDE = os.path.join(CSV_DIR, "drug_outliers_with_needed_mg_wide.csv")
try:
    p_s = phase3[phase3["種別"] == "先発"].copy()
    p_g = phase3[phase3["種別"] == "後発"].copy()

    # Suffix all columns then restore key columns for merge
    p_s = p_s.add_suffix("_先発").rename(columns={"regimen_id_先発": "regimen_id", "薬剤名_先発": "薬剤名"})
    p_g = p_g.add_suffix("_後発").rename(columns={"regimen_id_後発": "regimen_id", "薬剤名_後発": "薬剤名"})

    merged = pd.merge(p_s, p_g, on=["regimen_id", "薬剤名"], how="outer")
    merged.to_csv(OUT_CSV_WIDE, index=False, encoding="utf-8-sig")
    print(f"  ✓ 保存 (wide): {OUT_CSV_WIDE} ({len(merged)}行)")
except Exception as e:
    print("ワイド結合に失敗しました:", e)

# ----------------------------
# Cell6 Plot: BSA* × needed_mg_month (P95 only)
# ----------------------------
if not phase3.empty:
    topN = 10
    top_abbr = phase3["薬剤名"].value_counts().head(topN).index.tolist()
    phase3["abbr_top"] = np.where(phase3["薬剤名"].isin(top_abbr), phase3["薬剤名"], "Other")

    for label in ["先発", "後発"]:
        sub = phase3[(phase3["種別"] == label)].dropna(subset=["最大ジャンプ_BSA", "月換算必要量_mg"]).copy()
        sub = sub[sub["BSA_近傍誤差"].isna() | (sub["BSA_近傍誤差"] <= 0.01)]
        if sub.empty:
            continue

        plt.figure(figsize=(9.5, 6))
        # 色分け（Otherは薄く）
        for k, g in sub.groupby("abbr_top"):
            alpha = 0.85 if k != "Other" else 0.15
            size = 30 if k != "Other" else 15
            plt.scatter(g["最大ジャンプ_BSA"], g["月換算必要量_mg"], s=size, alpha=alpha, label=k)

        plt.title(f"P95外れ値: 最大ジャンプ_BSA vs 月換算必要量 [{label}]", fontsize=12)
        plt.xlabel("最大ジャンプ_BSA (m²)")
        plt.yscale("log")
        plt.ylabel("月換算必要量 (mg/month, log scale)")
        plt.grid(True, alpha=0.25)
        plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=9)
        plt.tight_layout()

        out_png = os.path.join(FIG_DIR, f"p95_bsa_vs_needed_mg_month_{label}.png")
        plt.savefig(out_png, dpi=250, bbox_inches="tight")
        plt.show()
        print(f"  ✓ 保存: {out_png}")

    # 月換算必要量の分布（P95のみ、先発/後発比較）
    plt.figure(figsize=(8.5, 4.8))
    for label, a in [("先発", 0.60), ("後発", 0.60)]:
        sub = phase3[(phase3["種別"] == label)]["月換算必要量_mg"].dropna()
        plt.hist(sub, bins=40, alpha=a, label=label)
    plt.title("P95外れ値: 月換算必要量の分布", fontsize=12)
    plt.xlabel("月換算必要量 (mg/month)")
    plt.ylabel("件数")
    plt.legend()
    plt.grid(True, alpha=0.25, axis='y')
    plt.tight_layout()

    out_png = os.path.join(FIG_DIR, "p95_needed_mg_month_distribution.png")
    plt.savefig(out_png, dpi=250, bbox_inches="tight")
    plt.show()
    print(f"  ✓ 保存: {out_png}")
else:
    print("phase3 is empty. Check inputs / thresholds.")

print(f"\n{'='*80}")
print(f"完了！CSV・図を保存しました")
print('='*80)
