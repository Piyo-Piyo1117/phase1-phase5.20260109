# ============================================================
# Phase5: Paretoフロンティア新規格候補推定（決定論的解析）
# 入力: Phase4結果（安定候補：coverage_changed=False & reduction_changed=False）
# 出力: abbr単位のParetoフロンティア + 代表3点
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

IN_VARIATION_FLAGS = os.path.join(BASE_DIR, "phase4", "phase4_regimen_variation_flags.csv")
IN_ALL_POINTS = os.path.join(BASE_DIR, "phase4", "phase4_pair_all_points_with_pareto.csv")
IN_Y_STATS = os.path.join(BASE_DIR, "phase4", "phase4_Y_statistics.csv")

OUT_DIR = os.path.join(BASE_DIR, "phase5_pareto")
FIG_DIR = os.path.join(BASE_DIR, "figs2")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

OUT_PARETO = os.path.join(OUT_DIR, "phase5_pareto_frontier.csv")
OUT_SUMMARY = os.path.join(OUT_DIR, "phase5_summary_by_abbr.csv")

print("="*80)
print("【Phase5】Paretoフロンティア新規格候補推定")
print("="*80)

# ----------------------------
# Load & Filter
# ----------------------------
df_flags = pd.read_csv(IN_VARIATION_FLAGS, encoding="utf-8-sig")
df_all = pd.read_csv(IN_ALL_POINTS, encoding="utf-8-sig", dtype={"regimen_id": "string"})
df_stats = pd.read_csv(IN_Y_STATS, encoding="utf-8-sig")

# 安定条件フィルター
df_flags["coverage_changed"] = df_flags["coverage_changed"].astype(str).str.lower() == "true"
df_flags["reduction_changed"] = df_flags["reduction_changed"].astype(str).str.lower() == "true"
stable_mask = (~df_flags["coverage_changed"]) & (~df_flags["reduction_changed"])
df_stable_flags = df_flags[stable_mask][["pair_key", "abbr", "Y_mg"]].copy()

print(f"安定候補: {len(df_stable_flags)} 点\n")

# pair_key作成
df_all["pair_key"] = (df_all["abbr"].astype(str) + "||" + 
                      df_all["X1_mg"].astype(str) + "mg||" + 
                      df_all["X2_mg"].astype(str) + "mg")

# マージ
df_merge = df_stable_flags.merge(
    df_all[["pair_key", "Y_mg", "coverage", "reduction_yen_month", "dose_unit", "brand", "regimen_id"]],
    on=["pair_key", "Y_mg"], how="left"
).merge(
    df_stats[["pair_key", "Y_mg", "n_regimens", "coverage_IQR", "reduction_IQR"]],
    on=["pair_key", "Y_mg"], how="left"
).drop_duplicates(subset=["pair_key", "Y_mg", "brand", "regimen_id"])

# ----------------------------
# レジメン横断で集約（主解析用）
# 規格候補の単位：abbr, brand, pair_key, Y_mg
# ----------------------------
agg_cols = ["abbr", "brand", "pair_key", "Y_mg"]

df_agg = (
    df_merge
    .groupby(agg_cols, as_index=False)
    .agg(
        coverage_med=("coverage", "median"),
        coverage_iqr=("coverage", lambda x: np.subtract(*np.percentile(x, [75, 25]))),
        reduction_med=("reduction_yen_month", "median"),
        reduction_iqr=("reduction_yen_month", lambda x: np.subtract(*np.percentile(x, [75, 25]))),
        n_regimens=("regimen_id", lambda x: x.nunique()),
        dose_unit=("dose_unit", "first"),
    )
)

# 主解析ではレジメン数が2以上のものに限定
df_agg = df_agg[df_agg["n_regimens"] >= 2].copy()

# 保存（主解析の集約結果）
OUT_CROSS = os.path.join(OUT_DIR, "phase5_cross_regimen_agg.csv")
df_agg.to_csv(OUT_CROSS, index=False, encoding="utf-8-sig")
print(f"✓ {OUT_CROSS}")

# ----------------------------
# レジメン横断集約データでのPareto抽出（中央値ベース）
# 各abbr×brand内で coverage_med と reduction_med を最大化
# ----------------------------
def pareto_mask_xy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = (x >= x[i]) & (y >= y[i]) & ((x > x[i]) | (y > y[i]))
        dom[i] = False
        if dom.any():
            keep[i] = False
    return keep

agg_marked_list = []
for (abbr, brand), g in df_agg.groupby(["abbr", "brand"], as_index=False):
    g = g.copy()
    g["is_pareto"] = pareto_mask_xy(g["coverage_med"], g["reduction_med"])
    agg_marked_list.append(g)

df_agg_marked = pd.concat(agg_marked_list, axis=0) if agg_marked_list else df_agg.copy()
df_agg_pareto = df_agg_marked[df_agg_marked["is_pareto"]].copy()

OUT_CROSS_PARETO = os.path.join(OUT_DIR, "phase5_cross_regimen_pareto.csv")
df_agg_pareto.to_csv(OUT_CROSS_PARETO, index=False, encoding="utf-8-sig")
print(f"✓ {OUT_CROSS_PARETO}")

# ----------------------------
# 集約Paretoの代表3点サマリー（abbr×brand）
# 指標は中央値（coverage_med, reduction_med）を使用
# ----------------------------
summary_rows_cross = []
for (abbr, brand), g in df_agg_pareto.groupby(["abbr", "brand"]):
    g = g.copy()

    if g.empty:
        continue

    max_delta_idx = g["reduction_med"].idxmax()
    max_cov_idx = g["coverage_med"].idxmax()

    cov_range = g["coverage_med"].max() - g["coverage_med"].min()
    red_range = g["reduction_med"].max() - g["reduction_med"].min()

    if cov_range > 1e-12 and red_range > 1e-12:
        cov_n = (g["coverage_med"] - g["coverage_med"].min()) / cov_range
        red_n = (g["reduction_med"] - g["reduction_med"].min()) / red_range
        g["balanced_score"] = cov_n + red_n
        balanced_idx = g["balanced_score"].idxmax()
    else:
        balanced_idx = max_delta_idx

    summary_rows_cross.append({
        "abbr": abbr,
        "brand": brand,
        "pareto_points": len(g),

        "max_delta_Y": g.loc[max_delta_idx, "Y_mg"],
        "max_delta_reduction_med": g.loc[max_delta_idx, "reduction_med"],
        "max_delta_coverage_med": g.loc[max_delta_idx, "coverage_med"],

        "max_coverage_Y": g.loc[max_cov_idx, "Y_mg"],
        "max_coverage_reduction_med": g.loc[max_cov_idx, "reduction_med"],
        "max_coverage_coverage_med": g.loc[max_cov_idx, "coverage_med"],

        "balanced_Y": g.loc[balanced_idx, "Y_mg"],
        "balanced_reduction_med": g.loc[balanced_idx, "reduction_med"],
        "balanced_coverage_med": g.loc[balanced_idx, "coverage_med"],
    })

df_cross_summary = pd.DataFrame(summary_rows_cross).sort_values("max_delta_reduction_med", ascending=False)

# pair_keyからX1_mg/X2_mgを抽出
def extract_pair_info(row):
    pk = str(row["pair_key"]) if "pair_key" in row.index else ""
    parts = pk.split("||")
    if len(parts) >= 3:
        x1_str = parts[1].replace("mg", "")
        x2_str = parts[2].replace("mg", "")
        try:
            return pd.Series({"X1_mg": float(x1_str), "X2_mg": float(x2_str)})
        except:
            return pd.Series({"X1_mg": np.nan, "X2_mg": np.nan})
    return pd.Series({"X1_mg": np.nan, "X2_mg": np.nan})

# 集約Paretoから X1/X2 を取得（最初の行から代表値）
for idx, row in df_cross_summary.iterrows():
    abbr, brand = row["abbr"], row["brand"]
    subset = df_agg_pareto[(df_agg_pareto["abbr"] == abbr) & (df_agg_pareto["brand"] == brand)]
    if not subset.empty:
        pair_info = extract_pair_info(subset.iloc[0])
        df_cross_summary.loc[idx, "X1_mg"] = pair_info["X1_mg"]
        df_cross_summary.loc[idx, "X2_mg"] = pair_info["X2_mg"]
        df_cross_summary.loc[idx, "dose_unit"] = subset.iloc[0]["dose_unit"]

OUT_CROSS_SUMMARY = os.path.join(OUT_DIR, "phase5_cross_regimen_summary.csv")
df_cross_summary.to_csv(OUT_CROSS_SUMMARY, index=False, encoding="utf-8-sig")
print(f"✓ {OUT_CROSS_SUMMARY}")

# ----------------------------
# Pareto判定
# ----------------------------
def pareto_mask(df, x_col, y_col):
    x, y = df[x_col].to_numpy(dtype=float), df[y_col].to_numpy(dtype=float)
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

# 各abbrでParetoフロンティアを判定
pareto_list = []
for abbr, g in df_merge.groupby("abbr"):
    g = g.copy()
    # brand × regimen_id の組み合わせごとにグループ化してPareto判定
    for (brand, rid), sub_g in g.groupby(["brand", "regimen_id"]):
        sub_g = sub_g.copy()
        sub_g["is_pareto"] = pareto_mask(sub_g, "coverage", "reduction_yen_month")
        pareto_list.append(sub_g)

df_all_marked = pd.concat(pareto_list, axis=0)
df_pareto = df_all_marked[df_all_marked["is_pareto"]].copy()

print(f"Paretoフロンティア点: {len(df_pareto)}")
print(f"薬剤数: {df_pareto['abbr'].nunique()}")
print(f"先発/後発別内訳:")
for brand in df_pareto["brand"].unique():
    count = len(df_pareto[df_pareto["brand"] == brand])
    print(f"  {brand}: {count}点")

# DTXの詳細分析
dtx_data = df_pareto[df_pareto["abbr"] == "DTX"]
if not dtx_data.empty:
    print(f"\n【DTX詳細】")
    print(f"  先発/後発: {dtx_data['brand'].unique()}")
    print(f"  レジメンID: {dtx_data['regimen_id'].unique()}")
    print(f"  Pareto点数: {len(dtx_data)}")
    print(f"  Y範囲: {dtx_data['Y_mg'].min():.0f}～{dtx_data['Y_mg'].max():.0f}mg")
    print(f"  → 理由: 単一ペア（{dtx_data['pair_key'].iloc[0]}）内で")
    print(f"          複数のY候補がPareto最適となっている（トレードオフ曲線）")
print()

# 代表3点選定（brand × regimen_id × abbr単位）
summary_rows = []
for (abbr, brand, rid), g in df_pareto.groupby(["abbr", "brand", "regimen_id"]):
    if len(g) == 0:
        continue
    
    max_delta_idx = g["reduction_yen_month"].idxmax()
    max_cov_idx = g["coverage"].idxmax()
    
    # balanced: 正規化スコア
    cov_range = g["coverage"].max() - g["coverage"].min()
    red_range = g["reduction_yen_month"].max() - g["reduction_yen_month"].min()
    
    if cov_range > 1e-6 and red_range > 1e-6:
        cov_n = (g["coverage"] - g["coverage"].min()) / cov_range
        red_n = (g["reduction_yen_month"] - g["reduction_yen_month"].min()) / red_range
        g["balanced_score"] = cov_n + red_n
        balanced_idx = g["balanced_score"].idxmax()
    else:
        balanced_idx = max_delta_idx
    
    summary_rows.append({
        "abbr": abbr,
        "brand": brand,
        "regimen_id": rid,
        "pareto_points": len(g),
        "max_delta_Y": g.loc[max_delta_idx, "Y_mg"],
        "max_delta_reduction": g.loc[max_delta_idx, "reduction_yen_month"],
        "max_delta_coverage": g.loc[max_delta_idx, "coverage"],
        "max_coverage_Y": g.loc[max_cov_idx, "Y_mg"],
        "max_coverage_reduction": g.loc[max_cov_idx, "reduction_yen_month"],
        "max_coverage_coverage": g.loc[max_cov_idx, "coverage"],
        "balanced_Y": g.loc[balanced_idx, "Y_mg"],
        "balanced_reduction": g.loc[balanced_idx, "reduction_yen_month"],
        "balanced_coverage": g.loc[balanced_idx, "coverage"]
    })

df_summary = pd.DataFrame(summary_rows).sort_values("max_delta_reduction", ascending=False)

# 保存
df_pareto.to_csv(OUT_PARETO, index=False, encoding="utf-8-sig")
df_summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
print(f"✓ {OUT_PARETO}")
print(f"✓ {OUT_SUMMARY}\n")

# ----------------------------
# 可視化
# ----------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Paretoフロンティア
ax = axes[0]
for (abbr, brand, rid) in df_summary[["abbr", "brand", "regimen_id"]].drop_duplicates().values:
    sub = df_pareto[(df_pareto["abbr"] == abbr) & 
                    (df_pareto["brand"] == brand) & 
                    (df_pareto["regimen_id"] == rid)]
    label = f"{abbr} ({brand}, {rid})" if len(df_summary) > 7 else f"{abbr}"
    ax.plot(sub["coverage"]*100, sub["reduction_yen_month"]/1000,
           marker="o", markersize=6, linewidth=2, alpha=0.7, label=label)
    
    # Y_mgラベルを各Pareto点に付ける
    for _, row in sub.iterrows():
        ax.annotate(f"{row['Y_mg']:.0f}mg", 
                   xy=(row["coverage"]*100, row["reduction_yen_month"]/1000),
                   xytext=(3, 3), textcoords="offset points",
                   fontsize=7, alpha=0.8,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="gray", alpha=0.6))

ax.set_xlabel("改善率 (%)", fontsize=11)
ax.set_ylabel("削減額 (千円)", fontsize=11)
ax.set_title("Paretoフロンティア（安定候補のみ）", fontsize=12, weight="bold")
ax.legend(loc="best", fontsize=8)
ax.grid(alpha=0.3)

# 代表3点比較
ax = axes[1]
x = np.arange(len(df_summary))
width = 0.25
ax.bar(x - width, df_summary["max_delta_reduction"]/1000, width, label="max_delta", color="red", alpha=0.8)
ax.bar(x, df_summary["max_coverage_reduction"]/1000, width, label="max_coverage", color="blue", alpha=0.8)
ax.bar(x + width, df_summary["balanced_reduction"]/1000, width, label="balanced", color="green", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(df_summary["abbr"], rotation=45, ha="right")
ax.set_ylabel("削減額 (千円)", fontsize=11)
ax.set_title("代表点タイプ別削減額", fontsize=12, weight="bold")
ax.legend()
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
OUT_PNG = os.path.join(FIG_DIR, "phase5_pareto_frontier.png")
plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print(f"✓ {OUT_PNG}")

# ----------------------------
# 可視化（集約版：レジメン横断の中央値ベース）
# ----------------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))

# 左：集約Paretoフロンティア（abbr×brand、coverage_med vs reduction_med）
ax2 = axes2[0]
for (abbr, brand), g in df_agg_pareto.groupby(["abbr", "brand"]):
    g = g.sort_values("coverage_med").copy()
    label = f"{abbr} ({brand})"
    ax2.plot(g["coverage_med"]*100, g["reduction_med"]/1000,
             marker="o", linewidth=2, alpha=0.8, label=label)

# 代表点（集約サマリー）に注釈（X1-X2ペア情報を含む）
for _, row in df_cross_summary.iterrows():
    x1, x2 = row.get("X1_mg", np.nan), row.get("X2_mg", np.nan)
    pair_str = f"({x1:.0f}-{x2:.0f}mg)" if pd.notna(x1) and pd.notna(x2) else ""
    
    rep_points = [
        ("maxΔ", row["max_delta_Y"], row["max_delta_coverage_med"], row["max_delta_reduction_med"]),
        ("maxC", row["max_coverage_Y"], row["max_coverage_coverage_med"], row["max_coverage_reduction_med"]),
        ("bal",  row["balanced_Y"],    row["balanced_coverage_med"],   row["balanced_reduction_med"]),
    ]
    for tag, ymg, cov, red in rep_points:
        label = f"{tag}:Y={ymg:.0f}mg\n{pair_str}" if pair_str else f"{tag}:{ymg:.0f}mg"
        ax2.annotate(label,
                     xy=(cov*100, red/1000),
                     xytext=(4, 4), textcoords="offset points",
                     fontsize=7,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.6))

ax2.set_xlabel("改善率 (%)")
ax2.set_ylabel("削減額 (千円)")
ax2.set_title("Paretoフロンティア（安定候補・レジメン横断集約）", weight="bold")
ax2.grid(alpha=0.3)
ax2.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, ncol=1)

# 右：代表点タイプ別削減額（abbr×brand、中央値）
ax3 = axes2[1]
x = np.arange(len(df_cross_summary))
width = 0.25
ax3.bar(x - width, df_cross_summary["max_delta_reduction_med"]/1000, width, label="max_delta", color="red", alpha=0.8)
ax3.bar(x,         df_cross_summary["max_coverage_reduction_med"]/1000, width, label="max_coverage", color="blue", alpha=0.8)
ax3.bar(x + width, df_cross_summary["balanced_reduction_med"]/1000, width, label="balanced", color="green", alpha=0.8)
ax3.set_xticks(x)
ax3.set_xticklabels(df_cross_summary.apply(lambda r: f"{r['abbr']}({r['brand']})", axis=1), rotation=45, ha="right")
ax3.set_ylabel("削減額 (千円)")
ax3.set_title("代表点タイプ別削減額（集約・中央値）", weight="bold")
ax3.legend()
ax3.grid(alpha=0.3, axis="y")

plt.tight_layout()
OUT_PNG_CROSS = os.path.join(FIG_DIR, "phase5_pareto_frontier_cross.png")
plt.savefig(OUT_PNG_CROSS, dpi=150, bbox_inches="tight")
print(f"✓ {OUT_PNG_CROSS}")

print("\n" + "="*80)
print("完了")
print(f"\n【薬剤別Pareto点数】")
for idx, row in df_summary.iterrows():
    print(f"  {row['abbr']:10s} ({row['brand']:4s}, {row['regimen_id']:6s}): {row['pareto_points']:.0f}点")
print(f"\n合計削減額（max_delta）: {df_summary['max_delta_reduction'].sum():,.0f}円")
print("="*80)
