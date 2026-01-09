# ============================================================
# Phase4: レジメンID毎の集計（ペア別Pareto・代表3点）
# Input:
#   phase3_Y_scan_result.csv
#     regimen_id, abbr, dose_unit, pair_idx, X1_mg, X2_mg, Y_mg, Y_price_estimated,
#     delta_cost_monthly_total, delta_cost_monthly_mean,
#     improved_cases, zero_effect_cases, worse_cases, valid_cases, total_cases, improvement_rate
#
# Output:
#   CSV: phase4_pair_all_points_with_pareto.csv
#   CSV: phase4_pair_rep3_points.csv
#   PNG: phase4_all_points_global.png
#   PNG: phase4_topN_pairs_pareto_grid.png
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Meiryo', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
IN_PHASE3 = os.path.join(BASE_DIR, "outlier_annotated_csvs", "phase3_Y_scan_result_originator.csv")

OUT_DIR = os.path.join(BASE_DIR, "phase4")
FIG_DIR = os.path.join(BASE_DIR, "figs2")  # figs2に保存
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

OUT_ALL = os.path.join(OUT_DIR, "phase4_pair_all_points_with_pareto.csv")
OUT_REP = os.path.join(OUT_DIR, "phase4_pair_rep3_points.csv")
OUT_STATS = os.path.join(OUT_DIR, "phase4_Y_statistics.csv")
OUT_PNG_GLOBAL = os.path.join(FIG_DIR, "phase4_all_points_global.png")
OUT_PNG_GRID   = os.path.join(FIG_DIR, "phase4_topN_pairs_pareto_grid.png")

TOPN = 12  # 上位ペア表示数（3x4グリッド）

# ABC Analysis Thresholds (薬剤優先度分類)
ABC_A_THRESHOLD = 0.70  # A群：累積比率70%以下
ABC_B_THRESHOLD = 0.90  # B群：累積比率90%以下

# ----------------------------
# Helpers
# ----------------------------
def pareto_mask_maximize(df, x_col, y_col):
    """x,y を最大化するPareto（nondominated）マスク"""
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    n = len(df)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = (x >= x[i]) & (y >= y[i]) & ((x > x[i]) | (y > y[i]))
        dom[i] = False
        if dom.any():
            keep[i] = False
    return keep

def rep3_from_pareto(df_pareto, cov_col="coverage", red_col="reduction_yen_month"):
    """
    Pareto集合から代表3点を選ぶ：
      - max_delta: 削減額最大
      - max_coverage: カバー率最大
      - balanced: 正規化(cov+red)最大
    """
    if df_pareto.empty:
        return df_pareto.iloc[0:0].copy()

    d = df_pareto.copy()
    d[red_col] = pd.to_numeric(d[red_col], errors="coerce")
    d[cov_col] = pd.to_numeric(d[cov_col], errors="coerce")

    # 1) max delta
    i_delta = d[red_col].idxmax()
    # 2) max coverage
    i_cov = d[cov_col].idxmax()

    # 3) balanced
    red_min, red_max = d[red_col].min(), d[red_col].max()
    cov_min, cov_max = d[cov_col].min(), d[cov_col].max()

    if red_max > red_min:
        red_n = (d[red_col] - red_min) / (red_max - red_min)
    else:
        red_n = d[red_col] * 0.0

    if cov_max > cov_min:
        cov_n = (d[cov_col] - cov_min) / (cov_max - cov_min)
    else:
        cov_n = d[cov_col] * 0.0

    d["balanced_score"] = red_n + cov_n
    i_bal = d["balanced_score"].idxmax()

    # 3 indices -> DataFrame（重複点も含めて一旦作る）
    rep = d.loc[[i_delta, i_cov, i_bal]].copy()

    # 行（点）ごとに、どの代表属性に該当するかを集約する
    def label_for_index(ix):
        tags = []
        if ix == i_delta: tags.append("max_delta")
        if ix == i_cov:   tags.append("max_coverage")
        if ix == i_bal:   tags.append("balanced")
        return "&".join(tags) if tags else "pareto"

    rep["rep_type"] = [label_for_index(ix) for ix in rep.index]

    # 同一行が重複しているなら、rep_typeを結合して1行に潰す
    rep = (rep.groupby(rep.index)
             .agg(lambda s: s.iloc[0] if s.name != "rep_type" else "&".join(sorted(set(s))))
          )

    rep = rep.reset_index(drop=True)
    return rep

# ----------------------------
# Load
# ----------------------------
if not os.path.exists(IN_PHASE3):
    raise FileNotFoundError(f"not found: {IN_PHASE3}")

df = pd.read_csv(IN_PHASE3, encoding="utf-8-sig", dtype={"regimen_id": "string"})
required = [
    "regimen_id","abbr","dose_unit","pair_idx","X1_mg","X2_mg","Y_mg","Y_price_estimated",
    "delta_cost_monthly_total","improved_cases","total_cases"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Phase3 CSVに必要列が不足: {missing}")

# ----------------------------
# Build clean metrics (robust)
# ----------------------------
df = df.copy()
df["Y_mg"] = pd.to_numeric(df["Y_mg"], errors="coerce")
df["delta_cost_monthly_total"] = pd.to_numeric(df["delta_cost_monthly_total"], errors="coerce")
df["improved_cases"] = pd.to_numeric(df["improved_cases"], errors="coerce")
df["total_cases"] = pd.to_numeric(df["total_cases"], errors="coerce")

# coverage は improvement_rate を信用せず、常に improved/total から作る（列揺れに強い）
df["coverage"] = np.where(df["total_cases"] > 0, df["improved_cases"] / df["total_cases"], np.nan)
df["reduction_yen_month"] = df["delta_cost_monthly_total"]

# key（薬剤と既存規格構成で統合：同じabbr+X1+X2なら別レジメンでも同一扱い）
df["pair_key"] = (df["abbr"].astype(str) + "||" + 
                  df["X1_mg"].astype(str) + "mg||" + 
                  df["X2_mg"].astype(str) + "mg")

# 無効行落とし
df = df.dropna(subset=["Y_mg","coverage","reduction_yen_month"])
df = df[df["total_cases"] > 0]

print(f"Loaded rows: {len(df)}")
print(f"Pairs (regimen_id, abbr): {df['pair_key'].nunique()}")

# ----------------------------
# Pair-wise Pareto + Rep3
# ----------------------------
all_points = []
rep_points = []

for key, g in df.groupby("pair_key"):
    g = g.copy()
    # Pareto within this pair only
    pm = pareto_mask_maximize(g, "coverage", "reduction_yen_month")
    g["is_pareto"] = pm

    # representative 3 points from pareto set
    gp = g[g["is_pareto"]].copy()
    rep = rep3_from_pareto(gp, "coverage", "reduction_yen_month")

    all_points.append(g)

    if not rep.empty:
        rep_points.append(rep)

df_all = pd.concat(all_points, axis=0)
df_rep = pd.concat(rep_points, axis=0) if rep_points else pd.DataFrame()

# Save CSVs
df_all.to_csv(OUT_ALL, index=False, encoding="utf-8-sig")
print(f"[SAVE] {OUT_ALL} rows={len(df_all)}")

if not df_rep.empty:
    # 代表点だけの見やすい列
    keep = [
        "regimen_id","abbr","dose_unit","pair_idx","X1_mg","X2_mg","Y_mg","Y_price_estimated",
        "reduction_yen_month","coverage","improved_cases","total_cases","rep_type","is_pareto","pair_key"
    ]
    keep = [c for c in keep if c in df_rep.columns]
    df_rep = df_rep[keep].copy()
    df_rep.to_csv(OUT_REP, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {OUT_REP} rows={len(df_rep)}")
else:
    print("[WARN] rep points empty")

# ----------------------------
# Statistics: 同一Y_mgでのcoverage/reduction IQR
# ----------------------------
print("\n" + "="*80)
print("Calculating statistics for same Y_mg across regimens...")

stats_list = []
for key, g in df_all.groupby("pair_key"):
    for y_mg, y_group in g.groupby("Y_mg"):
        n_regimens = y_group["regimen_id"].nunique()
        
        # coverage statistics
        cov = y_group["coverage"].dropna()
        cov_mean = cov.mean() if len(cov) > 0 else np.nan
        cov_std = cov.std() if len(cov) > 1 else np.nan
        cov_min = cov.min() if len(cov) > 0 else np.nan
        cov_max = cov.max() if len(cov) > 0 else np.nan
        cov_q1 = cov.quantile(0.25) if len(cov) > 0 else np.nan
        cov_q3 = cov.quantile(0.75) if len(cov) > 0 else np.nan
        cov_iqr = cov_q3 - cov_q1 if not (np.isnan(cov_q1) or np.isnan(cov_q3)) else np.nan
        
        # reduction statistics
        red = y_group["reduction_yen_month"].dropna()
        red_mean = red.mean() if len(red) > 0 else np.nan
        red_std = red.std() if len(red) > 1 else np.nan
        red_min = red.min() if len(red) > 0 else np.nan
        red_max = red.max() if len(red) > 0 else np.nan
        red_q1 = red.quantile(0.25) if len(red) > 0 else np.nan
        red_q3 = red.quantile(0.75) if len(red) > 0 else np.nan
        red_iqr = red_q3 - red_q1 if not (np.isnan(red_q1) or np.isnan(red_q3)) else np.nan
        
        # Extract abbr, X1, X2 from pair_key
        parts = key.split("||")
        abbr = parts[0]
        x1_str = parts[1] if len(parts) > 1 else ""
        x2_str = parts[2] if len(parts) > 2 else ""
        
        stats_list.append({
            "pair_key": key,
            "abbr": abbr,
            "X1_mg_str": x1_str,
            "X2_mg_str": x2_str,
            "Y_mg": y_mg,
            "n_regimens": n_regimens,
            "n_datapoints": len(y_group),
            "coverage_mean": cov_mean,
            "coverage_std": cov_std,
            "coverage_min": cov_min,
            "coverage_q1": cov_q1,
            "coverage_median": cov.median() if len(cov) > 0 else np.nan,
            "coverage_q3": cov_q3,
            "coverage_max": cov_max,
            "coverage_IQR": cov_iqr,
            "reduction_mean": red_mean,
            "reduction_std": red_std,
            "reduction_min": red_min,
            "reduction_q1": red_q1,
            "reduction_median": red.median() if len(red) > 0 else np.nan,
            "reduction_q3": red_q3,
            "reduction_max": red_max,
            "reduction_IQR": red_iqr,
        })

df_stats = pd.DataFrame(stats_list)
df_stats.to_csv(OUT_STATS, index=False, encoding="utf-8-sig")
print(f"[SAVE] {OUT_STATS} rows={len(df_stats)}")
print(f"  - Coverage IQR range: {df_stats['coverage_IQR'].min():.6f} ~ {df_stats['coverage_IQR'].max():.6f}")
print(f"  - Reduction IQR range: {df_stats['reduction_IQR'].min():.0f} ~ {df_stats['reduction_IQR'].max():.0f} yen")
print("="*80 + "\n")

# 変化判定用の簡易フラグCSV（レジメン間差の有無を即確認）
df_variation = df_stats.copy()
df_variation["coverage_changed"] = (
    (df_variation["n_regimens"] > 1) &
    ((df_variation["coverage_IQR"].fillna(0) > 0) | (df_variation["coverage_std"].fillna(0) > 0))
)
df_variation["reduction_changed"] = (
    (df_variation["n_regimens"] > 1) &
    ((df_variation["reduction_IQR"].fillna(0) > 0) | (df_variation["reduction_std"].fillna(0) > 0))
)

OUT_VARIATION = os.path.join(OUT_DIR, "phase4_regimen_variation_flags.csv")
df_variation[[
    "pair_key","abbr","Y_mg","n_regimens",
    "coverage_mean","coverage_std","coverage_IQR","coverage_changed",
    "reduction_mean","reduction_std","reduction_IQR","reduction_changed"
]].to_csv(OUT_VARIATION, index=False, encoding="utf-8-sig")
print(f"[SAVE] {OUT_VARIATION} rows={len(df_variation)}")

# 変化あり（True）→ レジメン別の詳細を出力
changed_mask = (df_variation["coverage_changed"]) | (df_variation["reduction_changed"]) 
df_changed_keys = df_variation.loc[changed_mask, ["pair_key","abbr","Y_mg"]].drop_duplicates()
if not df_changed_keys.empty:
    # df_allから該当キーのレジメン別行を抽出
    df_changed_details = df_all.merge(df_changed_keys, on=["pair_key","abbr","Y_mg"], how="inner")
    keep_cols_det = [
        "pair_key","abbr","Y_mg","regimen_id","dose_unit",
        "coverage","reduction_yen_month","improved_cases","total_cases"
    ]
    df_changed_details = df_changed_details[[c for c in keep_cols_det if c in df_changed_details.columns]].copy()
    OUT_CHANGED = os.path.join(OUT_DIR, "phase4_regimen_variation_details.csv")
    df_changed_details.to_csv(OUT_CHANGED, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {OUT_CHANGED} rows={len(df_changed_details)}")
else:
    print("[INFO] No regimen-level variations detected (changed=False for all).")

# 変化なし（False）→ レジメン横断で集約（合算）
stable_mask = (~df_variation["coverage_changed"]) & (~df_variation["reduction_changed"]) 
df_stable_keys = df_variation.loc[stable_mask, ["pair_key","abbr","Y_mg","n_regimens","coverage_mean","reduction_mean"]].drop_duplicates()
if not df_stable_keys.empty:
    df_stable_all = df_all.merge(df_stable_keys[["pair_key","abbr","Y_mg"]], on=["pair_key","abbr","Y_mg"], how="inner")
    # 合算（レジメン横断）: improved_cases/total_cases、削減額合計
    agg = (df_stable_all.groupby(["pair_key","abbr","Y_mg"], as_index=False)
            .agg({
                "regimen_id": "nunique",
                "improved_cases": "sum",
                "total_cases": "sum",
                "reduction_yen_month": "sum"
            }))
    agg = agg.rename(columns={"regimen_id": "n_regimens_agg", "reduction_yen_month": "reduction_agg_yen_month"})
    agg["coverage_agg"] = agg.apply(lambda r: (r["improved_cases"] / r["total_cases"]) if r["total_cases"] > 0 else 0.0, axis=1)
    OUT_STABLE = os.path.join(OUT_DIR, "phase4_regimen_stable_aggregated.csv")
    agg.to_csv(OUT_STABLE, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {OUT_STABLE} rows={len(agg)}")
else:
    print("[INFO] No stable keys found (all varied).")
    agg = pd.DataFrame()

# ----------------------------
# Stable Data: ABC Analysis (薬剤単位)
# ----------------------------
print("\nPerforming ABC analysis on stable data (by abbr)...")

if not agg.empty:
    # abbr単位で削減額を集計
    abbr_stable = (agg.groupby("abbr", as_index=False)
                   .agg({"reduction_agg_yen_month": "sum"}))
    abbr_stable = abbr_stable.sort_values("reduction_agg_yen_month", ascending=False)
    
    # ABC分析
    total_red_stable = abbr_stable["reduction_agg_yen_month"].sum()
    abbr_stable["cumsum"] = abbr_stable["reduction_agg_yen_month"].cumsum()
    abbr_stable["cumratio"] = abbr_stable["cumsum"] / total_red_stable if total_red_stable > 0 else 0.0
    
    # ABC分類
    abbr_stable["ABC"] = "C"
    abbr_stable.loc[abbr_stable["cumratio"] <= ABC_A_THRESHOLD, "ABC"] = "A"
    abbr_stable.loc[(abbr_stable["cumratio"] > ABC_A_THRESHOLD) & (abbr_stable["cumratio"] <= ABC_B_THRESHOLD), "ABC"] = "B"
    
    # 出力
    OUT_STABLE_ABC = os.path.join(OUT_DIR, "phase4_stable_ABC_analysis.csv")
    abbr_stable.to_csv(OUT_STABLE_ABC, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {OUT_STABLE_ABC} rows={len(abbr_stable)}")
    
    # ABC統計表示
    a_count = (abbr_stable["ABC"] == "A").sum()
    b_count = (abbr_stable["ABC"] == "B").sum()
    c_count = (abbr_stable["ABC"] == "C").sum()
    a_sum = abbr_stable[abbr_stable["ABC"] == "A"]["reduction_agg_yen_month"].sum()
    b_sum = abbr_stable[abbr_stable["ABC"] == "B"]["reduction_agg_yen_month"].sum()
    c_sum = abbr_stable[abbr_stable["ABC"] == "C"]["reduction_agg_yen_month"].sum()
    
    print(f"A群（～{ABC_A_THRESHOLD*100:.0f}%）: {a_count}薬剤 | 削減額: {a_sum:,.0f}円")
    print(f"B群（～{ABC_B_THRESHOLD*100:.0f}%）: {b_count}薬剤 | 削減額: {b_sum:,.0f}円")
    print(f"C群（～100%）: {c_count}薬剤 | 削減額: {c_sum:,.0f}円")
    print(f"合計: {total_red_stable:,.0f}円")
    
    # グラフ：A群のみプロット
    plot_abbrs_stable = abbr_stable[abbr_stable["ABC"] == "A"]["abbr"].tolist()
    
    if plot_abbrs_stable:
        # merge：abbr_stableと元のstable_aggregatedを結合して Y_mg情報を取得
        agg_with_abc = agg.merge(abbr_stable[["abbr","ABC"]], on="abbr", how="left")
        agg_a = agg_with_abc[agg_with_abc["ABC"] == "A"].sort_values("Y_mg")
        
        n_drugs = len(plot_abbrs_stable)
        if n_drugs <= 6:
            fig, axes = plt.subplots(2, 3, figsize=(14, 8))
            axes = axes.flatten()
        else:
            rows = int(np.ceil(n_drugs / 4))
            fig, axes = plt.subplots(rows, 4, figsize=(16, 3.4*rows))
            axes = axes.flatten()
        
        # 図全体のタイトル
        fig.suptitle("安定データ（レジメン間変化なし）のABC分析", fontsize=16, weight="bold", color="green", y=0.98)
        
        for i, abbr in enumerate(plot_abbrs_stable):
            if i >= len(axes):
                break
            
            sub = agg_a[agg_a["abbr"] == abbr].copy()
            ax = axes[i]
            
            ax.plot(sub["Y_mg"], sub["reduction_agg_yen_month"], lw=2, marker="o", markersize=5, color="green")
            
            # 最大削減額の点
            best_idx = sub["reduction_agg_yen_month"].idxmax()
            best_Y = sub.loc[best_idx, "Y_mg"]
            best_red = sub.loc[best_idx, "reduction_agg_yen_month"]
            
            ax.scatter([best_Y], [best_red], color="green", s=100, zorder=5, marker="*", edgecolor="darkgreen", linewidth=2)
            ax.annotate(
                f"Y={best_Y:.0f}mg\n(最大{best_red:,.0f}円)",
                xy=(best_Y, best_red),
                xytext=(5, 5), textcoords="offset points",
                fontsize=8, color="darkgreen", weight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightgreen", edgecolor="darkgreen", alpha=0.8)
            )
            
            ax.set_title(f"{abbr} [安定]", fontsize=11, weight="bold", color="darkgreen")
            ax.set_xlabel("Y (mg)", fontsize=9)
            ax.set_ylabel("削減額（合算, 円）", fontsize=9)
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=8)
        
        for j in range(i+1, len(axes)):
            axes[j].axis("off")
        
        plt.tight_layout()
        OUT_PNG_STABLE = os.path.join(FIG_DIR, "phase4_stable_ABC_plot.png")
        plt.savefig(OUT_PNG_STABLE, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVE] {OUT_PNG_STABLE}")
else:
    print("[INFO] No stable data to analyze for ABC.")

# ----------------------------
# Regimen内：薬剤別の構成比・累積比率・Pareto判定
# ----------------------------
# 各regimen_id内で、薬剤abbrごとに「最も削減額が大きいY」を代表点として採用し、
# その代表点で構成比（regimen内の削減額に占める割合）、累積比率、Pareto判定（x=coverage, y=reduction）を計算する。

print("Building regimen-level composition (abbr share, cumulative ratio, regimen-internal Pareto)...")

# abbr代表点の抽出（regimen_id × abbr 単位で最大削減額のYを採用）
df_best_abbr = (
    df_all.sort_values(["regimen_id", "abbr", "reduction_yen_month"], ascending=[True, True, False])
          .groupby(["regimen_id", "abbr"], as_index=False)
          .first()
)

# regimen内で構成比・累積比率・Pareto判定を付与
regimen_comp_rows = []
for rid, g in df_best_abbr.groupby("regimen_id"):
    g = g.copy()
    # 構成比計算
    total_red = g["reduction_yen_month"].sum()
    g["share"] = g["reduction_yen_month"] / total_red if total_red > 0 else 0.0
    # 降順で累積比率
    g = g.sort_values("reduction_yen_month", ascending=False)
    g["cumratio"] = g["share"].cumsum()
    # regimen内Pareto（x=coverage, y=reduction）
    pm = pareto_mask_maximize(g, "coverage", "reduction_yen_month")
    g["is_pareto_in_regimen"] = pm
    regimen_comp_rows.append(g)

df_regimen_comp = pd.concat(regimen_comp_rows, axis=0) if regimen_comp_rows else pd.DataFrame()

# 出力列の整形
keep_cols = [
    "regimen_id", "abbr", "dose_unit", "Y_mg", "coverage", "reduction_yen_month",
    "share", "cumratio", "is_pareto_in_regimen"
]
df_regimen_comp = df_regimen_comp[[c for c in keep_cols if c in df_regimen_comp.columns]].copy()

OUT_REGIMEN_COMP = os.path.join(OUT_DIR, "phase4_regimen_abbr_composition.csv")
df_regimen_comp.to_csv(OUT_REGIMEN_COMP, index=False, encoding="utf-8-sig")
print(f"[SAVE] {OUT_REGIMEN_COMP} rows={len(df_regimen_comp)}")

# 補助出力：各regimen内の合計削減額（確認用）
df_regimen_totals = (df_regimen_comp.groupby("regimen_id", as_index=False)["reduction_yen_month"].sum()
                      .rename(columns={"reduction_yen_month": "regimen_total_reduction_yen_month"}))
OUT_REGIMEN_TOTALS = os.path.join(OUT_DIR, "phase4_regimen_totals.csv")
df_regimen_totals.to_csv(OUT_REGIMEN_TOTALS, index=False, encoding="utf-8-sig")
print(f"[SAVE] {OUT_REGIMEN_TOTALS} rows={len(df_regimen_totals)}")

# ----------------------------
# Global plot (distribution only + rep points highlight)
# ----------------------------
fig, ax = plt.subplots(figsize=(12, 8))

# all points (gray)
ax.scatter(
    df_all["coverage"]*100,
    df_all["reduction_yen_month"],
    c="lightgray", s=15, alpha=0.25, label="All points (all pairs)"
)

# pareto points (outline)
dp = df_all[df_all["is_pareto"]].copy()
ax.scatter(
    dp["coverage"]*100,
    dp["reduction_yen_month"],
    facecolors="none", edgecolors="black", s=45, linewidths=1.2, alpha=0.8, label="Pareto (within each pair)"
)

# representative points (red star)
if not df_rep.empty:
    # Color by rep_type
    color_map = {"max_delta": "red", "max_coverage": "blue", "balanced": "green"}
    
    # Filter balanced: show only when both red and blue exist in same pair
    df_rep_filtered = df_rep.copy()
    # Reconstruct pair_key for filtering (薬剤+規格構成)
    df_rep_filtered["pair_key"] = (df_rep_filtered["abbr"].astype(str) + "||" + 
                                     df_rep_filtered["X1_mg"].astype(str) + "mg||" + 
                                     df_rep_filtered["X2_mg"].astype(str) + "mg")
    for key in df_rep_filtered["pair_key"].unique():
        pair_reps = df_rep_filtered[df_rep_filtered["pair_key"] == key]
        rep_types = set(pair_reps["rep_type"])
        # If both max_delta and max_coverage don't exist, remove balanced
        if "balanced" in rep_types and not ({"max_delta", "max_coverage"}.issubset(rep_types)):
            df_rep_filtered = df_rep_filtered[~((df_rep_filtered["pair_key"] == key) & (df_rep_filtered["rep_type"] == "balanced"))]
    
    for rep_type, color in color_map.items():
        subset = df_rep_filtered[df_rep_filtered["rep_type"] == rep_type]
        if not subset.empty:
            label_text = {"max_delta": "削減額最大", "max_coverage": "カバー率最大", "balanced": "バランス型"}[rep_type]
            ax.scatter(
                subset["coverage"]*100,
                subset["reduction_yen_month"],
                c=color, marker="*", s=160, alpha=0.9, edgecolors="dark"+color if color!="blue" else "darkblue", linewidths=1.5,
                label=f"{label_text} ({rep_type})"
            )
    # Add Y_mg labels
    for _, row in df_rep_filtered.iterrows():
        color = color_map.get(row["rep_type"], "red")
        edge_color = "dark"+color if color != "blue" else "darkblue"
        ax.annotate(
            f"{row['Y_mg']:.0f}mg",
            xy=(row["coverage"]*100, row["reduction_yen_month"]),
            xytext=(5, 5), textcoords="offset points",
            fontsize=7, color=edge_color, weight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=edge_color, alpha=0.7)
        )

ax.set_xlabel("Coverage (% improved cases)", fontsize=12)
ax.set_ylabel("Cost reduction (yen/month)", fontsize=12)
ax.set_title("Phase4: All points + Pair-wise Pareto + Representative points", fontsize=14, weight="bold")
ax.grid(True, alpha=0.3)
# 凡例の重複を除外
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc="best", fontsize=10)

plt.tight_layout()
plt.savefig(OUT_PNG_GLOBAL, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"[SAVE] {OUT_PNG_GLOBAL}")

# ----------------------------
# TopN pair detail grid (rank by best reduction within pair)
# ----------------------------

# ----------------------------
# TopN pair detail grid (rank by best reduction within pair)
# ----------------------------
# pick best per pair (max reduction)
best_per_pair = df_all.loc[df_all.groupby("pair_key")["reduction_yen_month"].idxmax()].copy()
best_per_pair = best_per_pair.sort_values("reduction_yen_month", ascending=False)

top_pairs = best_per_pair.head(TOPN)["pair_key"].tolist()
print(f"Top pairs plotted: {len(top_pairs)}")

n = len(top_pairs)
if n > 0:
    # grid size: 3x4
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0*cols, 3.2*rows))
    axes = np.array(axes).reshape(-1)

    for i, key in enumerate(top_pairs):
        ax = axes[i]
        g = df_all[df_all["pair_key"] == key].copy()
        gp = g[g["is_pareto"]].copy()
        # rep points for this pair
        if not df_rep.empty:
            rr = df_rep[(df_rep["abbr"].astype(str) + "||" + 
                         df_rep["X1_mg"].astype(str) + "mg||" + 
                         df_rep["X2_mg"].astype(str) + "mg") == key].copy()
        else:
            rr = pd.DataFrame()

        # レジメンIDリストと色マップ作成
        regimen_ids = sorted(g["regimen_id"].unique())
        n_regimens = len(regimen_ids)
        
        # all points: レジメンが複数ある場合のみ色分け、1つなら灰色
        if n_regimens == 1:
            # 単一レジメン→灰色のまま
            ax.scatter(g["coverage"]*100, g["reduction_yen_month"], 
                      c="lightgray", s=15, alpha=0.35)
        else:
            # 複数レジメン→各点について全レジメンが重なるかチェック
            if n_regimens <= 10:
                cmap = plt.cm.tab10
            else:
                cmap = plt.cm.Set3
            regimen_colors = {rid: cmap(j % cmap.N) for j, rid in enumerate(regimen_ids)}
            
            # 各点(Y_mg, coverage, reduction)でレジメン数をカウント
            g["point_key"] = (g["Y_mg"].round(2).astype(str) + "_" + 
                             g["coverage"].round(6).astype(str) + "_" + 
                             g["reduction_yen_month"].round(2).astype(str))
            point_regimen_count = g.groupby("point_key")["regimen_id"].nunique()
            g["regimen_count_at_point"] = g["point_key"].map(point_regimen_count)
            
            # 全レジメン共通の点は灰色、一部のみの点は色分け
            g_common = g[g["regimen_count_at_point"] == n_regimens]
            g_partial = g[g["regimen_count_at_point"] < n_regimens]
            
            if not g_common.empty:
                ax.scatter(g_common["coverage"]*100, g_common["reduction_yen_month"], 
                          c="lightgray", s=15, alpha=0.35)
            
            for rid in regimen_ids:
                g_sub = g_partial[g_partial["regimen_id"] == rid]
                if not g_sub.empty:
                    ax.scatter(g_sub["coverage"]*100, g_sub["reduction_yen_month"], 
                              c=[regimen_colors[rid]], s=15, alpha=0.4, label=f"{rid}")
        
        # pareto: 単一レジメンなら黒枠のみ、複数なら全レジメン共通は黒枠、一部は色分け
        if n_regimens == 1:
            ax.scatter(gp["coverage"]*100, gp["reduction_yen_month"], 
                      facecolors="none", edgecolors="black", s=40, linewidths=1.0, alpha=0.9)
        else:
            # Pareto点も同様にカウント
            gp["point_key"] = (gp["Y_mg"].round(2).astype(str) + "_" + 
                              gp["coverage"].round(6).astype(str) + "_" + 
                              gp["reduction_yen_month"].round(2).astype(str))
            point_regimen_count_p = gp.groupby("point_key")["regimen_id"].nunique()
            gp["regimen_count_at_point"] = gp["point_key"].map(point_regimen_count_p)
            
            gp_common = gp[gp["regimen_count_at_point"] == n_regimens]
            gp_partial = gp[gp["regimen_count_at_point"] < n_regimens]
            
            if not gp_common.empty:
                ax.scatter(gp_common["coverage"]*100, gp_common["reduction_yen_month"], 
                          facecolors="none", edgecolors="black", s=40, linewidths=1.0, alpha=0.9)
            
            for rid in regimen_ids:
                gp_sub = gp_partial[gp_partial["regimen_id"] == rid]
                if not gp_sub.empty:
                    ax.scatter(gp_sub["coverage"]*100, gp_sub["reduction_yen_month"], 
                              facecolors=[regimen_colors[rid]], edgecolors="black", 
                              s=40, linewidths=1.0, alpha=0.7)
        # reps: 代表点は赤/青/緑の★、複数レジメンの場合のみエッジ色で区別
        if not rr.empty:
            # Color by rep_type
            rep_color_map = {"max_delta": "red", "max_coverage": "blue", "balanced": "green"}
            
            # Filter balanced: show only when both red and blue exist
            rr_filtered = rr.copy()
            rep_types = set(rr["rep_type"])
            if "balanced" in rep_types and not ({"max_delta", "max_coverage"}.issubset(rep_types)):
                rr_filtered = rr_filtered[rr_filtered["rep_type"] != "balanced"]
            
            # 代表点プロット
            for _, row in rr_filtered.iterrows():
                rep_type = row["rep_type"]
                face_color = rep_color_map.get(rep_type.split("&")[0] if "&" in rep_type else rep_type, "red")
                
                if n_regimens == 1:
                    # 単一レジメン→従来通りの濃い色エッジ
                    edge_color = "dark" + face_color if face_color != "blue" else "darkblue"
                else:
                    # 複数レジメン→レジメン色エッジ
                    rid = row["regimen_id"]
                    edge_color = regimen_colors.get(rid, "black")
                
                ax.scatter(row["coverage"]*100, row["reduction_yen_month"], 
                          c=face_color, marker="*", s=120,
                          alpha=0.9, edgecolors=edge_color, linewidths=2.0, zorder=5)
                
                # Y_mg labels
                ax.annotate(
                    f"{row['Y_mg']:.0f}mg",
                    xy=(row["coverage"]*100, row["reduction_yen_month"]),
                    xytext=(3, 3), textcoords="offset points",
                    fontsize=6, color="black", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=edge_color, alpha=0.8)
                )

        # title (key format: abbr||X1mg||X2mg)
        parts = key.split("||")
        abbr = parts[0]
        x1_x2 = f"({parts[1]}, {parts[2]})" if len(parts) >= 3 else ""
        unit = g["dose_unit"].iloc[0] if "dose_unit" in g.columns and len(g) else ""
        ax.set_title(f"{abbr} {x1_x2}\n{unit}", fontsize=9, weight="bold")
        ax.set_xlabel("Coverage [%]", fontsize=8)
        ax.set_ylabel("Reduction [yen/month]", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
        
        # 凡例（レジメンIDのみ、小さく表示）
        if n_regimens > 1:
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=6, framealpha=0.7)

    # hide unused axes
    for j in range(i+1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(OUT_PNG_GRID, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] {OUT_PNG_GRID}")
print("\n" + "="*80)
print("DONE (Phase4).")
print(f"- ALL points : {OUT_ALL}")
print(f"- Rep3 points: {OUT_REP if not df_rep.empty else '(none)'}")
print(f"- Statistics : {OUT_STATS}")
print(f"- FIGs       : {FIG_DIR}")
print("="*80)