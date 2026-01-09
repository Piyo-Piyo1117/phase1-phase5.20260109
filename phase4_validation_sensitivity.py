# ============================================================
# 検証Phase4（Validation Phase4） + 感度分析（log価格推定）
#
# 目的
#  A) Phase3で抽出した Y候補（Y_mg）だけを取り出し、
#     全症例（全BSA/体重レンジで作った needed_mg 分布）で
#     「現行規格のみ」vs「現行+Y追加」を再計算して Phase4 指標を再作成する。
#
#  B) 価格推定を「規格間調整（log式）」に差し替えた版も同じ手順で算出し、
#     ベースケースとの比較（感度分析）を可能にする。
#
# 入力（最低限）
#  1) phase3_Y_scan_result.csv
#     - regimen_id, abbr, dose_unit, pair_idx, X1_mg, X2_mg, Y_mg, (Y_price_estimated 任意)
#  2) patient_needed_mg.csv（全症例）
#     - regimen_id, abbr, case_id, needed_mg   # これが必須
#     ※BSA/体重から needed_mg を作る前段は本コード範囲外（既に作れている前提）
#  3) vial_master.csv（薬剤ごとの既存規格と薬価）
#     - abbr, strength_mg, price_yen
#
# 出力
#  - phase4_validation_base.csv         （ベース推定）
#  - phase4_validation_log.csv          （log推定）
#  - phase4_validation_rep3_base.csv
#  - phase4_validation_rep3_log.csv
#  - figs2/phase4_validation_global_base.png
#  - figs2/phase4_validation_global_log.png
#  - figs2/phase4_validation_grid_base.png
#  - figs2/phase4_validation_grid_log.png
# ============================================================

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Meiryo', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ----------------------------
# Paths (編集してください)
# ----------------------------
BASE_DIR = r"C:\Users\chibi\卒論＆学会発表\output"

IN_PHASE3 = os.path.join(BASE_DIR, "outlier_annotated_csvs", "phase3_Y_scan_result.csv")

# 全症例（全BSA/体重レンジ）から作った needed_mg 分布
IN_CASES  = os.path.join(BASE_DIR, "phase4_inputs", "patient_needed_mg.csv")

# 既存規格（strength）と薬価
IN_VIAL_MASTER = os.path.join(BASE_DIR, "master", "vial_master.csv")

OUT_DIR = os.path.join(BASE_DIR, "phase4_validation")
FIG_DIR = os.path.join(BASE_DIR, "figs2")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

TOPN = 12
ROUNDING_MG = 1.0   # DPで mg を整数化する刻み（0.1は重くなるのでまず1mg推奨）
EXTRA_UNITS_MULT = 3  # needed を少し超えた領域まで探索するための係数（安全側）


# ----------------------------
# Helpers: DP最安（needed_mg以上）
# ----------------------------
def cheapest_cost_for_need(needed_mg, strengths_mg, prices_yen, rounding_mg=1.0, extra_mult=3):
    """
    needed_mg 以上を満たす最小コスト（円）を返す。
    - strengths_mg: [s1, s2, ...] (mg)
    - prices_yen  : [p1, p2, ...] (yen)
    実装：unbounded knap (min-cost) を「必要量以上」で評価
    """
    if needed_mg <= 0:
        return 0.0
    if len(strengths_mg) == 0:
        return np.nan

    # 単位化（丸め）
    ru = float(rounding_mg)
    need_u = int(math.ceil(needed_mg / ru))
    sizes_u = [int(math.ceil(s / ru)) for s in strengths_mg]
    costs = [float(p) for p in prices_yen]

    max_size_u = max(sizes_u)
    limit = need_u + max_size_u * extra_mult

    # dp[t] = tユニット達成の最小コスト
    INF = 10**30
    dp = np.full(limit + 1, INF, dtype=float)
    dp[0] = 0.0

    # unbounded
    for t in range(limit + 1):
        if dp[t] >= INF:
            continue
        base = dp[t]
        for su, c in zip(sizes_u, costs):
            nt = t + su
            if nt <= limit and base + c < dp[nt]:
                dp[nt] = base + c

    best = dp[need_u:].min()
    if best >= INF:
        return np.nan
    return float(best)


# ----------------------------
# Helpers: 価格推定（ベース/感度）
# ----------------------------
def estimate_price_linear(strength_mg, known_strengths, known_prices):
    """
    ベースケース：price vs strength を単純線形補間（近傍2点）
    """
    s = float(strength_mg)
    ks = np.asarray(known_strengths, dtype=float)
    kp = np.asarray(known_prices, dtype=float)
    if len(ks) == 0:
        return np.nan
    if len(ks) == 1:
        # 1点しかないなら比例で外挿（粗いが安全側）
        return float(kp[0] * (s / ks[0]))

    # 並べ替え
    order = np.argsort(ks)
    ks, kp = ks[order], kp[order]

    # 範囲外は外挿（端2点）
    if s <= ks[0]:
        x1, x2 = ks[0], ks[1]
        y1, y2 = kp[0], kp[1]
    elif s >= ks[-1]:
        x1, x2 = ks[-2], ks[-1]
        y1, y2 = kp[-2], kp[-1]
    else:
        idx = np.searchsorted(ks, s)
        x1, x2 = ks[idx - 1], ks[idx]
        y1, y2 = kp[idx - 1], kp[idx]

    if x2 == x1:
        return float(y1)
    return float(y1 + (y2 - y1) * (s - x1) / (x2 - x1))


def estimate_price_log(strength_mg, known_strengths, known_prices, mode="price_vs_logS"):
    """
    感度分析：規格間調整（log式）
    mode:
      - "price_vs_logS" : price = a + b*log(S)
      - "logP_vs_logS"  : log(price) = a + b*log(S)  -> price = exp(a + b*log(S))
    """
    s = float(strength_mg)
    ks = np.asarray(known_strengths, dtype=float)
    kp = np.asarray(known_prices, dtype=float)
    if len(ks) < 2:
        # 点が少なすぎる場合は線形にフォールバック
        return estimate_price_linear(s, ks, kp)

    # log(S)
    x = np.log(ks)
    if mode == "logP_vs_logS":
        y = np.log(np.clip(kp, 1e-9, None))
    else:
        y = kp

    # 最小二乗（1次）
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = coef[0], coef[1]

    pred = a + b * np.log(s)
    if mode == "logP_vs_logS":
        return float(np.exp(pred))
    return float(pred)


# ----------------------------
# Helpers: Pareto + 代表点（上書きバグ回避：複合ラベル）
# ----------------------------
def pareto_mask_maximize(df, x_col, y_col):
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
    Pareto集合から代表点（max_delta, max_coverage, balanced）を選ぶ。
    同一点に重なる場合は "max_delta&balanced" のように複合ラベル化する。
    """
    if df_pareto.empty:
        return df_pareto.iloc[0:0].copy()

    d = df_pareto.copy()
    d[red_col] = pd.to_numeric(d[red_col], errors="coerce")
    d[cov_col] = pd.to_numeric(d[cov_col], errors="coerce")
    d = d.dropna(subset=[red_col, cov_col])
    if d.empty:
        return d

    i_delta = d[red_col].idxmax()
    i_cov   = d[cov_col].idxmax()

    red_min, red_max = d[red_col].min(), d[red_col].max()
    cov_min, cov_max = d[cov_col].min(), d[cov_col].max()

    red_n = (d[red_col] - red_min) / (red_max - red_min) if red_max > red_min else d[red_col] * 0.0
    cov_n = (d[cov_col] - cov_min) / (cov_max - cov_min) if cov_max > cov_min else d[cov_col] * 0.0
    d["balanced_score"] = red_n + cov_n
    i_bal = d["balanced_score"].idxmax()

    rep = d.loc[[i_delta, i_cov, i_bal]].copy()

    def label(ix):
        tags = []
        if ix == i_delta: tags.append("max_delta")
        if ix == i_cov:   tags.append("max_coverage")
        if ix == i_bal:   tags.append("balanced")
        return "&".join(tags) if tags else "pareto"

    rep["rep_type"] = [label(ix) for ix in rep.index]

    # 同一点重複を「1行」に統合（rep_typeのみ集合化）
    grp = rep.groupby(rep.index)
    rep2 = []
    for idx, g in grp:
        row = g.iloc[0].copy()
        row["rep_type"] = "&".join(sorted(set(g["rep_type"].astype(str).tolist())))
        rep2.append(row)
    rep = pd.DataFrame(rep2).reset_index(drop=True)
    return rep


# ----------------------------
# Load inputs
# ----------------------------
for p in [IN_PHASE3, IN_CASES, IN_VIAL_MASTER]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"not found: {p}")

df3 = pd.read_csv(IN_PHASE3, encoding="utf-8-sig", dtype={"regimen_id": "string"})
cases = pd.read_csv(IN_CASES, encoding="utf-8-sig", dtype={"regimen_id": "string"})
vials = pd.read_csv(IN_VIAL_MASTER, encoding="utf-8-sig")

# 必須チェック
need_cols3 = ["regimen_id", "abbr", "dose_unit", "pair_idx", "X1_mg", "X2_mg", "Y_mg"]
need_case_cols = ["regimen_id", "abbr", "case_id", "needed_mg"]
need_vial_cols = ["abbr", "strength_mg", "price_yen"]

miss3 = [c for c in need_cols3 if c not in df3.columns]
missc = [c for c in need_case_cols if c not in cases.columns]
missv = [c for c in need_vial_cols if c not in vials.columns]
if miss3: raise ValueError(f"phase3 CSVに必要列が不足: {miss3}")
if missc: raise ValueError(f"cases CSVに必要列が不足: {missc}")
if missv: raise ValueError(f"vial_master CSVに必要列が不足: {missv}")

# 型整形
for c in ["X1_mg","X2_mg","Y_mg"]:
    df3[c] = pd.to_numeric(df3[c], errors="coerce")
cases["needed_mg"] = pd.to_numeric(cases["needed_mg"], errors="coerce")
vials["strength_mg"] = pd.to_numeric(vials["strength_mg"], errors="coerce")
vials["price_yen"] = pd.to_numeric(vials["price_yen"], errors="coerce")

# pair_key
df3["pair_key"] = df3["regimen_id"].astype(str) + "||" + df3["abbr"].astype(str)
cases["pair_key"] = cases["regimen_id"].astype(str) + "||" + cases["abbr"].astype(str)

# Phase3で抽出された「候補Y」集合（重複除去）
cand = df3.dropna(subset=["Y_mg","X1_mg","X2_mg"]).copy()
cand = cand[["regimen_id","abbr","dose_unit","pair_idx","X1_mg","X2_mg","Y_mg","pair_key"]].drop_duplicates()
print(f"Phase3 candidates: {len(cand)} rows, pairs={cand['pair_key'].nunique()}")

# cases 側は needed_mg が有効なもの
cases = cases.dropna(subset=["needed_mg"])
cases = cases[cases["needed_mg"] > 0]
print(f"Cases: {len(cases)} rows, pairs={cases['pair_key'].nunique()}")


# ----------------------------
# Core: 1候補（pair_key, Y_mg）を全症例で再計算
# ----------------------------
def evaluate_candidate_for_pair(pair_key, y_mg, x_strengths, x_prices, y_price):
    """
    pair_keyの全症例に対し、
    現行（Xのみ）と 新規（X+Y）で最安コストを計算し、改善指標を返す。
    """
    sub = cases[cases["pair_key"] == pair_key]
    if sub.empty:
        return None

    strengths_base = list(x_strengths)
    prices_base = list(x_prices)

    strengths_new = strengths_base + [y_mg]
    prices_new = prices_base + [y_price]

    # 各症例で最安を計算
    need_list = sub["needed_mg"].to_numpy(dtype=float)

    base_costs = []
    new_costs = []
    for need in need_list:
        cb = cheapest_cost_for_need(need, strengths_base, prices_base, ROUNDING_MG, EXTRA_UNITS_MULT)
        cn = cheapest_cost_for_need(need, strengths_new, prices_new, ROUNDING_MG, EXTRA_UNITS_MULT)
        base_costs.append(cb)
        new_costs.append(cn)

    base_costs = np.asarray(base_costs, dtype=float)
    new_costs = np.asarray(new_costs, dtype=float)
    valid = np.isfinite(base_costs) & np.isfinite(new_costs)

    if valid.sum() == 0:
        return None

    red = (base_costs - new_costs)  # 正なら削減
    redv = red[valid]

    improved = int((redv > 0).sum())
    worse = int((redv < 0).sum())
    zero = int((redv == 0).sum())
    total = int(valid.sum())

    total_reduction = float(redv.sum())
    mean_reduction = float(redv.mean()) if total > 0 else np.nan
    coverage = float(improved / total) if total > 0 else np.nan

    return {
        "pair_key": pair_key,
        "Y_mg": float(y_mg),
        "Y_price_estimated": float(y_price),
        "reduction_yen_month": total_reduction,
        "delta_cost_monthly_mean": mean_reduction,
        "improved_cases": improved,
        "worse_cases": worse,
        "zero_effect_cases": zero,
        "valid_cases": total,
        "total_cases": total,
        "coverage": coverage,
    }


# ----------------------------
# Prepare per-drug existing strengths/prices
# ----------------------------
vials = vials.dropna(subset=["abbr","strength_mg","price_yen"])
vials = vials[(vials["strength_mg"] > 0) & (vials["price_yen"] > 0)]

drug_map = {}
for abbr, g in vials.groupby("abbr"):
    drug_map[abbr] = (g["strength_mg"].to_numpy(dtype=float), g["price_yen"].to_numpy(dtype=float))


# ----------------------------
# Run: Base (linear) + Sensitivity (log)
# ----------------------------
rows_base = []
rows_log = []

# log推定の種類（必要なら "logP_vs_logS" に変更）
LOG_MODE = "price_vs_logS"

for _, r in cand.iterrows():
    pair_key = r["pair_key"]
    abbr = r["abbr"]
    rid = r["regimen_id"]
    y_mg = float(r["Y_mg"])

    if abbr not in drug_map:
        continue

    known_s, known_p = drug_map[abbr]

    # ベース：線形補間
    y_price_base = estimate_price_linear(y_mg, known_s, known_p)
    # 感度：log式
    y_price_log  = estimate_price_log(y_mg, known_s, known_p, mode=LOG_MODE)

    # 現行規格セットは「vial_masterにある既存規格」全てを使う（推奨）
    # ※もし "X1,X2だけで現行を定義したい" 場合は、ここを r["X1_mg"], r["X2_mg"] に置換
    x_strengths = known_s
    x_prices = known_p

    out_base = evaluate_candidate_for_pair(pair_key, y_mg, x_strengths, x_prices, y_price_base)
    out_log  = evaluate_candidate_for_pair(pair_key, y_mg, x_strengths, x_prices, y_price_log)

    if out_base is None or out_log is None:
        continue

    # 付帯情報
    for out in (out_base, out_log):
        out["regimen_id"] = rid
        out["abbr"] = abbr
        out["dose_unit"] = r["dose_unit"]
        out["pair_idx"] = r["pair_idx"]
        out["X1_mg"] = r["X1_mg"]
        out["X2_mg"] = r["X2_mg"]

    rows_base.append(out_base)
    rows_log.append(out_log)

df_base = pd.DataFrame(rows_base)
df_log  = pd.DataFrame(rows_log)

print(f"Evaluated (base): {len(df_base)} candidates")
print(f"Evaluated (log) : {len(df_log)} candidates")


# ----------------------------
# Phase4: Pair-wise Pareto + Rep3
# ----------------------------
def build_phase4_outputs(df_eval):
    df = df_eval.copy()
    df["pair_key"] = df["regimen_id"].astype(str) + "||" + df["abbr"].astype(str)

    all_points = []
    rep_points = []

    for key, g in df.groupby("pair_key"):
        g = g.copy()
        pm = pareto_mask_maximize(g, "coverage", "reduction_yen_month")
        g["is_pareto"] = pm

        gp = g[g["is_pareto"]].copy()
        rep = rep3_from_pareto(gp, "coverage", "reduction_yen_month")

        all_points.append(g)
        if not rep.empty:
            # rep の is_pareto を明示
            rep["is_pareto"] = True
            rep_points.append(rep)

    df_all = pd.concat(all_points, axis=0) if all_points else pd.DataFrame()
    df_rep = pd.concat(rep_points, axis=0) if rep_points else pd.DataFrame()
    return df_all, df_rep


df_all_base, df_rep_base = build_phase4_outputs(df_base)
df_all_log,  df_rep_log  = build_phase4_outputs(df_log)

# Save CSV
OUT_ALL_BASE = os.path.join(OUT_DIR, "phase4_validation_base.csv")
OUT_REP_BASE = os.path.join(OUT_DIR, "phase4_validation_rep3_base.csv")
OUT_ALL_LOG  = os.path.join(OUT_DIR, "phase4_validation_log.csv")
OUT_REP_LOG  = os.path.join(OUT_DIR, "phase4_validation_rep3_log.csv")

df_all_base.to_csv(OUT_ALL_BASE, index=False, encoding="utf-8-sig")
df_rep_base.to_csv(OUT_REP_BASE, index=False, encoding="utf-8-sig")
df_all_log.to_csv(OUT_ALL_LOG, index=False, encoding="utf-8-sig")
df_rep_log.to_csv(OUT_REP_LOG, index=False, encoding="utf-8-sig")

print(f"[SAVE] {OUT_ALL_BASE}")
print(f"[SAVE] {OUT_REP_BASE}")
print(f"[SAVE] {OUT_ALL_LOG}")
print(f"[SAVE] {OUT_REP_LOG}")


# ----------------------------
# Plotting (global + grid)
# ----------------------------
def plot_global(df_all, df_rep, out_png, title):
    fig, ax = plt.subplots(figsize=(12, 8))

    ax.scatter(df_all["coverage"]*100, df_all["reduction_yen_month"],
               c="lightgray", s=15, alpha=0.25, label="All points (Phase3 candidates, validation)")

    dp = df_all[df_all["is_pareto"]].copy()
    ax.scatter(dp["coverage"]*100, dp["reduction_yen_month"],
               facecolors="none", edgecolors="black", s=45, linewidths=1.2, alpha=0.8,
               label="Pareto (within each pair)")

    # rep points
    if not df_rep.empty:
        # 複合ラベル対応：含むかどうかで色を決める
        def pick_color(rep_type):
            if "max_delta" in rep_type:
                return "red"
            if "max_coverage" in rep_type:
                return "blue"
            if "balanced" in rep_type:
                return "green"
            return "gray"

        for _, row in df_rep.iterrows():
            rt = str(row.get("rep_type", ""))
            color = pick_color(rt)
            edge = "darkblue" if color == "blue" else ("dark" + color if color in ["red","green"] else "black")
            ax.scatter(row["coverage"]*100, row["reduction_yen_month"],
                       c=color, marker="*", s=160, alpha=0.9, edgecolors=edge, linewidths=1.5, zorder=5)
            ax.annotate(f"{row['Y_mg']:.0f}mg",
                        xy=(row["coverage"]*100, row["reduction_yen_month"]),
                        xytext=(5, 5), textcoords="offset points",
                        fontsize=7, color=edge, weight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=edge, alpha=0.7))

        # 凡例（代表3点）
        ax.scatter([], [], c="red", marker="*", s=160, label="Representative: includes max_delta")
        ax.scatter([], [], c="blue", marker="*", s=160, label="Representative: includes max_coverage")
        ax.scatter([], [], c="green", marker="*", s=160, label="Representative: includes balanced")

    ax.set_xlabel("Coverage (% improved cases)", fontsize=12)
    ax.set_ylabel("Cost reduction (yen/month)", fontsize=12)
    ax.set_title(title, fontsize=14, weight="bold")
    ax.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="best", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] {out_png}")


def plot_grid_topN(df_all, df_rep, out_png, topn=12):
    if df_all.empty:
        return

    # rank: pairごとの最大削減（候補内）で上位を選ぶ
    best_per_pair = df_all.loc[df_all.groupby("pair_key")["reduction_yen_month"].idxmax()].copy()
    best_per_pair = best_per_pair.sort_values("reduction_yen_month", ascending=False)
    top_pairs = best_per_pair.head(topn)["pair_key"].tolist()
    n = len(top_pairs)
    if n == 0:
        return

    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0*cols, 3.2*rows))
    axes = np.array(axes).reshape(-1)

    def pick_color(rt):
        rt = str(rt)
        if "max_delta" in rt:
            return "red"
        if "max_coverage" in rt:
            return "blue"
        if "balanced" in rt:
            return "green"
        return "gray"

    for i, key in enumerate(top_pairs):
        ax = axes[i]
        g = df_all[df_all["pair_key"] == key].copy()
        gp = g[g["is_pareto"]].copy()
        rr = df_rep[df_rep["pair_key"] == key].copy() if (not df_rep.empty and "pair_key" in df_rep.columns) else \
             df_rep[(df_rep["regimen_id"].astype(str)+"||"+df_rep["abbr"].astype(str)) == key].copy() if not df_rep.empty else pd.DataFrame()

        ax.scatter(g["coverage"]*100, g["reduction_yen_month"], c="lightgray", s=15, alpha=0.35)
        ax.scatter(gp["coverage"]*100, gp["reduction_yen_month"], facecolors="none", edgecolors="black", s=40, linewidths=1.0, alpha=0.9)

        if not rr.empty:
            for _, row in rr.iterrows():
                color = pick_color(row.get("rep_type", ""))
                edge = "darkblue" if color == "blue" else ("dark" + color if color in ["red","green"] else "black")
                ax.scatter(row["coverage"]*100, row["reduction_yen_month"],
                           c=color, marker="*", s=120, alpha=0.9, edgecolors=edge, linewidths=1.2, zorder=5)
                ax.annotate(f"{row['Y_mg']:.0f}mg",
                            xy=(row["coverage"]*100, row["reduction_yen_month"]),
                            xytext=(3, 3), textcoords="offset points",
                            fontsize=6, color=edge, weight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=edge, alpha=0.7))

        rid, abbr = key.split("||", 1)
        unit = g["dose_unit"].iloc[0] if "dose_unit" in g.columns and len(g) else ""
        ax.set_title(f"{abbr} ({rid})\n{unit}", fontsize=9, weight="bold")
        ax.set_xlabel("Coverage [%]", fontsize=8)
        ax.set_ylabel("Reduction [yen/month]", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)

    for j in range(i+1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] {out_png}")


# ファイル名
PNG_G_BASE = os.path.join(FIG_DIR, "phase4_validation_global_base.png")
PNG_G_LOG  = os.path.join(FIG_DIR, "phase4_validation_global_log.png")
PNG_GRID_BASE = os.path.join(FIG_DIR, "phase4_validation_grid_base.png")
PNG_GRID_LOG  = os.path.join(FIG_DIR, "phase4_validation_grid_log.png")

# pair_key を df_rep に付与（grid用に必要）
if not df_rep_base.empty:
    df_rep_base["pair_key"] = df_rep_base["regimen_id"].astype(str) + "||" + df_rep_base["abbr"].astype(str)
if not df_rep_log.empty:
    df_rep_log["pair_key"] = df_rep_log["regimen_id"].astype(str) + "||" + df_rep_log["abbr"].astype(str)

plot_global(df_all_base, df_rep_base, PNG_G_BASE, "Validation Phase4 (Base price: linear interpolation)")
plot_global(df_all_log,  df_rep_log,  PNG_G_LOG,  f"Validation Phase4 (Sensitivity: log price model, mode={LOG_MODE})")

plot_grid_topN(df_all_base, df_rep_base, PNG_GRID_BASE, TOPN)
plot_grid_topN(df_all_log,  df_rep_log,  PNG_GRID_LOG,  TOPN)

print("\n" + "="*80)
print("DONE (Validation Phase4 + Sensitivity).")
print(f"- OUT: {OUT_DIR}")
print(f"- FIG: {FIG_DIR}")
print("="*80)
