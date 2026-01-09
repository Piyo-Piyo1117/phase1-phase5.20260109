import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 日本語フォント設定
plt.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Meiryo', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# =====================
# Paths
# =====================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

IN_WIDE   = os.path.join(BASE_DIR, "drug_wide.csv")
IN_PRICES = os.path.join(BASE_DIR, "drugs_prices.csv")
IN_PHASE2 = os.path.join(BASE_DIR, "phase2_drug_step_metrics.csv")

OUT_DIR = os.path.join(BASE_DIR, "outlier_annotated_csvs")
FIG_DIR = os.path.join(BASE_DIR, "figs2")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

print("="*80)
print("【Phase3 薬剤Y規格スキャン分析】")
print("="*80)
print(f"\n入力ファイル:")
print(f"  - {IN_WIDE}")
print(f"  - {IN_PRICES}")
print(f"  - {IN_PHASE2}")
print(f"\n出力ディレクトリ: {OUT_DIR}")
print(f"図表ディレクトリ: {FIG_DIR}\n")

# スキャン刻み設定
USE_FIXED_10MG_STEP = True

# ABC分析設定
ABC_A_THRESHOLD = 0.70
ABC_B_THRESHOLD = 0.90
MAX_PLOT_DRUGS = 20

# =====================
# Load
# =====================
print("Loading data...")
df_wide = pd.read_csv(IN_WIDE, encoding="utf-8-sig", dtype={"regimen_id": "string"})
df_prices = pd.read_csv(IN_PRICES, encoding="utf-8-sig", dtype={"regimen_id": "string"})
df_phase2 = pd.read_csv(IN_PHASE2, encoding="utf-8-sig", dtype={"regimen_id": "string"})

# 数値変換
df_wide["calculated_dose_1回"] = pd.to_numeric(df_wide["calculated_dose_1回"], errors="coerce")
df_wide["times"] = pd.to_numeric(df_wide["times"], errors="coerce")
df_wide["cycle_days"] = pd.to_numeric(df_wide["cycle_days"], errors="coerce")

df_prices["strength"] = pd.to_numeric(df_prices["strength"], errors="coerce")
df_prices["price_yen"] = pd.to_numeric(df_prices["price_yen"], errors="coerce")

print(f"✓ drug_wide.csv: {len(df_wide):,} 行")
print(f"✓ drugs_prices.csv: {len(df_prices):,} 行")
print(f"✓ phase2_drug_step_metrics.csv: {len(df_phase2):,} 行\n")

# =====================
# ユーティリティ関数
# =====================
def dedupeByStrengthKeepCheapest(items):
    """strength重複は最安を残す"""
    best_price = {}
    for item in items:
        s = item[0]
        p = item[1]
        if s not in best_price or p < best_price[s]:
            best_price[s] = p
    return [(s, best_price[s]) for s in sorted(best_price.keys())]

def minCostGreedy(need, items):
    """貪欲法（大規模データ用フォールバック）"""
    if not items or need <= 0:
        return dict(cost=0.0, combo="-", waste=0.0, vials=0)
    
    pruned = dedupeByStrengthKeepCheapest(items)
    sorted_items = sorted(pruned, key=lambda x: x[0], reverse=True)
    
    remaining = need
    used = {}
    total_cost = 0
    
    for strength, price in sorted_items:
        count = int(remaining // strength)
        if count > 0:
            used[strength] = count
            total_cost += count * price
            remaining -= count * strength
    
    if remaining > 0:
        smallest = sorted_items[-1]
        used[smallest[0]] = used.get(smallest[0], 0) + 1
        total_cost += smallest[1]
        remaining -= smallest[0]
    
    combo_parts = [f"{s}mg×{n}" for s, n in sorted(used.items(), key=lambda x: -x[0])]
    combo = " + ".join(combo_parts)
    actual_total = sum(s * n for s, n in used.items())
    waste = actual_total - need
    total_vials = sum(used.values())
    
    return dict(cost=total_cost, combo=combo, waste=waste, vials=total_vials)

def min_cost_with_vials(dose, vials):
    """DP最適化（min(strength)基準で動的スケール）"""
    if not vials or not math.isfinite(dose) or dose <= 0:
        return dict(cost=0.0, combo="-", waste=0.0, vials=0)

    pruned = dedupeByStrengthKeepCheapest(vials)
    pruned = [(s, p) for s, p in pruned if s > 0]
    if not pruned:
        return dict(cost=0.0, combo="-", waste=0.0, vials=0)

    min_strength = min(s for s, _ in pruned)
    s_norm_list = [s / min_strength for s, _ in pruned]

    max_decimals = 0
    for s_norm in s_norm_list:
        s_str = f"{s_norm:.10f}".rstrip("0").rstrip(".")
        if "." in s_str:
            decimals = len(s_str.split(".")[1])
            max_decimals = max(max_decimals, decimals)

    scale = min(10 ** max_decimals, 10000) if max_decimals > 0 else 1

    arr = []
    for s_norm, (_, price) in zip(s_norm_list, pruned):
        s_u = int(round(s_norm * scale))
        arr.append((s_u, int(round(price))))

    dose_norm = dose / min_strength
    need_u = int(math.ceil(dose_norm * scale))
    max_s = max(s for s, _ in arr)
    LIMIT = need_u + max_s

    MAX_CHUNK_SIZE = 6000000
    if not math.isfinite(LIMIT) or LIMIT < 0 or LIMIT > MAX_CHUNK_SIZE:
        return minCostGreedy(dose, vials)

    INF = 1e15
    dp = [INF] * (LIMIT + 1)
    prev = [-1] * (LIMIT + 1)
    pick = [-1] * (LIMIT + 1)
    cnt = [0] * (LIMIT + 1)
    dp[0] = 0

    for u in range(LIMIT + 1):
        if dp[u] == INF:
            continue
        for i, (s_u, c) in enumerate(arr):
            v_u = u + s_u
            if v_u > LIMIT:
                continue
            nc = dp[u] + c
            nb = cnt[u] + 1
            if nc < dp[v_u] or (nc == dp[v_u] and nb < cnt[v_u]):
                dp[v_u] = nc
                prev[v_u] = u
                pick[v_u] = i
                cnt[v_u] = nb

    best_u = -1
    best_cost = INF
    best_waste_u = INF
    best_vials = INF
    for u in range(need_u, LIMIT + 1):
        if dp[u] == INF:
            continue
        cost = dp[u]
        waste_u = u - need_u
        vials_used = cnt[u]
        if (cost < best_cost or
            (cost == best_cost and waste_u < best_waste_u) or
            (cost == best_cost and waste_u == best_waste_u and vials_used < best_vials)):
            best_u = u
            best_cost = cost
            best_waste_u = waste_u
            best_vials = vials_used

    if best_u < 0:
        return dict(cost=float('inf'), combo="-", waste=0.0, vials=0)

    used_u = {}
    cur = best_u
    while cur > 0 and prev[cur] >= 0:
        idx = pick[cur]
        s_u = arr[idx][0]
        used_u[s_u] = used_u.get(s_u, 0) + 1
        cur = prev[cur]

    combo_parts = []
    total_waste_mg = best_waste_u / scale * min_strength
    for s_u, n in sorted(used_u.items(), key=lambda x: -x[0]):
        s_norm = s_u / scale
        s_mg = s_norm * min_strength
        combo_parts.append(f"{s_mg:g}mg×{n}")
    combo = " + ".join(combo_parts)

    return dict(cost=best_cost, combo=combo, waste=total_waste_mg, vials=best_vials)

def monthlyize_cost(cost_one_admin, times, cycle_days):
    """1回投与費用を月額換算する"""
    if pd.isna(cost_one_admin) or pd.isna(times) or pd.isna(cycle_days) or cycle_days == 0:
        return np.nan
    return float(cost_one_admin) * float(times) * (30.0 / float(cycle_days))

def p95_outliers(df, col):
    """95パーセンタイル以上を外れ値とする"""
    x = df[col].dropna()
    if len(x) == 0:
        return np.nan, df.iloc[0:0].copy()
    thr = x.quantile(0.95)
    out = df[df[col] >= thr].copy().sort_values(col, ascending=False)
    return float(thr), out

# =====================
# P95外れ値の特定
# =====================
col_jump = "|最大ジャンプ幅|_先発"
thr, outliers = p95_outliers(df_phase2, col_jump)

print("="*80)
print("【ステップ1】P95外れ値の特定")
print("="*80)
print(f"先発P95閾値: {thr:,.0f}円")
print(f"外れ値薬剤数: {len(outliers)}")

# dose_unit情報をマージ
outliers_with_unit = outliers.merge(
    df_wide[["regimen_id", "abbr", "dose_unit"]].drop_duplicates(),
    on=["regimen_id", "abbr"],
    how="left"
)

# 条件A: mg/m^2 または mg/kg に絞る
outliers_filtered = outliers_with_unit[
    outliers_with_unit["dose_unit"].str.contains("mg/m\^2|mg/kg", na=False, regex=True)
].copy()

print(f"条件A適用後（mg/m^2 or mg/kg）: {len(outliers_filtered)}薬剤")

# 外れ値のregimen_id + abbr を取得
outlier_keys = set(zip(outliers_filtered["regimen_id"].astype(str), outliers_filtered["abbr"].astype(str)))

# drug_wide で外れ値行のみをフィルター
df_95 = df_wide[df_wide.apply(lambda r: (str(r["regimen_id"]), str(r["abbr"])) in outlier_keys, axis=1)].copy()
print(f"対象データ行数: {len(df_95):,} 行\n")

# =====================
# 薬剤別Yスキャン
# =====================
top_drugs = outliers_filtered
print(f"解析対象薬剤数: {len(top_drugs)}\n")

# 先発・後発それぞれでスキャン
for brand_key, brand_label in [("originator", "先発"), ("generic", "後発")]:
    print("="*80)
    print(f"【ステップ2】{brand_label}医薬品のYスキャン")
    print("="*80)

    OUT_CSV = os.path.join(OUT_DIR, f"phase3_Y_scan_result_{brand_key}.csv")
    OUT_CSV_DETAIL = os.path.join(OUT_DIR, f"phase3_Y_scan_detail_{brand_key}.csv")
    OUT_CSV_ABC = os.path.join(OUT_DIR, f"phase3_ABC_analysis_{brand_key}.csv")
    OUT_PNG = os.path.join(FIG_DIR, f"phase3_Y_vs_delta_cost_{brand_key}.png")

    all_results = []
    all_details = []

    for idx, (_, drug_row) in enumerate(top_drugs.iterrows(), 1):
        rid = str(drug_row["regimen_id"])
        abbr = str(drug_row["abbr"])
        dose_unit = str(drug_row.get("dose_unit", ""))
        
        print(f"\n[{idx}/{len(top_drugs)}] {abbr} (regimen_id: {rid})")
        
        # 該当薬剤の症例データを取得
        cases = df_95[(df_95["regimen_id"] == rid) & (df_95["abbr"] == abbr)].copy()
        if cases.empty:
            print(f"  [SKIP] データなし")
            continue
        
        # バイアル情報を取得
        vials_df = df_prices[
            (df_prices["regimen_id"] == rid) & 
            (df_prices["abbr"] == abbr) &
            (df_prices["brand_or_generic"].str.lower() == brand_key)
        ].copy()
        
        if vials_df.empty:
            print(f"  [SKIP] バイアル情報なし")
            continue
        
        vials_df = vials_df.dropna(subset=["strength", "price_yen"])
        base_vials = list(zip(vials_df["strength"], vials_df["price_yen"]))
        base_vials = dedupeByStrengthKeepCheapest(base_vials)
        
        if len(base_vials) < 2:
            print(f"  [SKIP] バイアル規格が不足（{len(base_vials)}種類）")
            continue
        
        base_vials_sorted = sorted(base_vials, key=lambda x: x[0])
        strengths = [s for s, p in base_vials_sorted]
        
        print(f"  既存規格: {', '.join([f'{s}mg' for s in strengths])}")
        print(f"  症例数: {len(cases)}")
        
        drug_results = []
        
        # 隣接規格ペアごとにYスキャン
        for pair_idx in range(len(base_vials_sorted) - 1):
            X1, price_X1 = base_vials_sorted[pair_idx]
            X2, price_X2 = base_vials_sorted[pair_idx + 1]
            
            def estimate_price_Y(y_mg):
                """規格量に応じた薬価推定"""
                if y_mg <= X1:
                    return price_X1
                elif y_mg >= X2:
                    return price_X2
                else:
                    ratio_log = math.log(price_X2 / price_X1) / math.log(X2 / X1)
                    return price_X1 * ((y_mg / X1) ** ratio_log)
            
            # Yスキャン
            gap = X2 - X1
            if gap < 2:
                continue
            
            step = 10 if USE_FIXED_10MG_STEP else max(1, min(10, int(gap / 5)))
            Y_list = list(range(int(X1) + step, int(X2), step))
            if not Y_list:
                Y_list = [int((X1 + X2) / 2)]
            
            for Y in Y_list:
                Y_vials = base_vials + [(float(Y), estimate_price_Y(Y))]
                
                total_delta = 0.0
                improved_cases = 0
                valid_cases = 0
                
                for _, case in cases.iterrows():
                    dose = case["calculated_dose_1回"]
                    if pd.isna(dose) or dose <= 0:
                        continue
                    
                    result_base = min_cost_with_vials(dose, base_vials)
                    result_Y = min_cost_with_vials(dose, Y_vials)
                    
                    cost_base_1 = result_base["cost"]
                    cost_Y_1 = result_Y["cost"]
                    
                    cost_base_m = monthlyize_cost(cost_base_1, case["times"], case["cycle_days"])
                    cost_Y_m = monthlyize_cost(cost_Y_1, case["times"], case["cycle_days"])
                    
                    if pd.isna(cost_base_m) or pd.isna(cost_Y_m):
                        continue
                    
                    valid_cases += 1
                    delta = cost_base_m - cost_Y_m
                    if delta > 0:
                        total_delta += delta
                        improved_cases += 1
                
                drug_results.append({
                    "brand": brand_label,
                    "regimen_id": str(rid),
                    "abbr": str(abbr),
                    "dose_unit": dose_unit,
                    "pair_idx": pair_idx + 1,
                    "X1_mg": float(X1),
                    "X2_mg": float(X2),
                    "Y_mg": float(Y),
                    "Y_price_estimated": estimate_price_Y(Y),
                    "delta_cost_monthly_total": total_delta,
                    "delta_cost_monthly_mean": total_delta / valid_cases if valid_cases > 0 else 0.0,
                    "improved_cases": improved_cases,
                    "valid_cases": valid_cases,
                    "total_cases": len(cases),
                    "improvement_rate": improved_cases / len(cases) if len(cases) > 0 else 0
                })
        
        if drug_results:
            df_drug = pd.DataFrame(drug_results)
            best_idx = df_drug["delta_cost_monthly_total"].idxmax()
            best = df_drug.loc[best_idx]
            print(f"  [BEST] Y={best['Y_mg']:.0f}mg | 月額削減: {best['delta_cost_monthly_total']:,.0f}円")
            all_results.extend(drug_results)

    # =====================
    # 結果保存
    # =====================
    if all_results:
        result_df = pd.DataFrame(all_results)
        result_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"\n✓ {OUT_CSV} ({len(result_df)} 行)")
        
        # =====================
        # ABC分析
        # =====================
        print("\n" + "="*80)
        print(f"【ステップ3】ABC分析 ({brand_label})")
        print("="*80)
        
        summary = result_df.loc[result_df.groupby("abbr")["delta_cost_monthly_total"].idxmax()].copy()
        summary = summary.sort_values("delta_cost_monthly_total", ascending=False)
        
        total_reduction = summary["delta_cost_monthly_total"].sum()
        summary["cumsum"] = summary["delta_cost_monthly_total"].cumsum()
        summary["cumratio"] = summary["cumsum"] / total_reduction if total_reduction > 0 else 0
        summary["ABC"] = "C"
        summary.loc[summary["cumratio"] <= ABC_A_THRESHOLD, "ABC"] = "A"
        summary.loc[(summary["cumratio"] > ABC_A_THRESHOLD) & (summary["cumratio"] <= ABC_B_THRESHOLD), "ABC"] = "B"
        
        a_count = (summary["ABC"] == "A").sum()
        b_count = (summary["ABC"] == "B").sum()
        c_count = (summary["ABC"] == "C").sum()
        a_sum = summary[summary["ABC"] == "A"]["delta_cost_monthly_total"].sum()
        b_sum = summary[summary["ABC"] == "B"]["delta_cost_monthly_total"].sum()
        c_sum = summary[summary["ABC"] == "C"]["delta_cost_monthly_total"].sum()
        
        print(f"A群（～70%）: {a_count:2d}薬剤 | {a_sum:12,.0f}円")
        print(f"B群（～90%）: {b_count:2d}薬剤 | {b_sum:12,.0f}円")
        print(f"C群（～100%）: {c_count:2d}薬剤 | {c_sum:12,.0f}円")
        print(f"合計削減額: {total_reduction:,.0f}円/月")
        
        # ABC結果をCSV保存
        abc_result = summary[[
            "abbr", "regimen_id", "dose_unit", "ABC", 
            "delta_cost_monthly_total", "cumsum", "cumratio",
            "Y_mg", "X1_mg", "X2_mg"
        ]].copy()
        abc_result.to_csv(OUT_CSV_ABC, index=False, encoding="utf-8-sig")
        print(f"✓ {OUT_CSV_ABC}")
        
        # =====================
        # 可視化
        # =====================
        plot_abbrs = summary[summary["ABC"] == "A"]["abbr"].tolist()[:MAX_PLOT_DRUGS]
        
        if plot_abbrs:
            print(f"\n【ステップ4】可視化 ({len(plot_abbrs)}薬剤)")
            
            n_drugs = len(plot_abbrs)
            if n_drugs <= 6:
                fig, axes = plt.subplots(2, 3, figsize=(14, 8))
                axes = axes.flatten()
            else:
                rows = math.ceil(n_drugs / 4)
                fig, axes = plt.subplots(rows, 4, figsize=(16, 3.4 * rows))
                axes = axes.flatten()
            
            # 図全体のタイトル（先発/後発を赤字で明示）
            brand_label = "先発医薬品" if brand_key == "originator" else "後発医薬品"
            fig.suptitle(f"{brand_label}のY規格最適化分析結果（ABC分析A群）", 
                        fontsize=16, weight='bold', color='red', y=0.98)

            for i, abbr in enumerate(plot_abbrs):
                if i >= len(axes):
                    break

                sub = result_df[result_df["abbr"] == abbr].copy()
                dose_unit = sub["dose_unit"].iloc[0]
                ax = axes[i]

                colors = plt.cm.tab10(range(10))
                for pair_id, pair_data in sub.groupby("pair_idx"):
                    pair_data = pair_data.sort_values("Y_mg")
                    color = colors[int(pair_id - 1) % 10]
                    ax.plot(pair_data["Y_mg"], pair_data["delta_cost_monthly_total"],
                            lw=2, marker='o', markersize=4, color=color,
                            label=f"Pair{pair_id}")

                best_idx = sub["delta_cost_monthly_total"].idxmax()
                best_Y = sub.loc[best_idx, "Y_mg"]
                best_cost = sub.loc[best_idx, "delta_cost_monthly_total"]
                
                # 赤破線（最適Y規格）
                ax.axvline(best_Y, color="red", linestyle="--", alpha=0.7, linewidth=1.5)
                
                # 赤破線の数字と説明を追加
                ax.text(best_Y, ax.get_ylim()[1] * 0.95, 
                       f'最適Y={best_Y:.0f}mg\n(削減額最大)',
                       color='red', fontsize=7, weight='bold',
                       ha='center', va='top',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                edgecolor='red', alpha=0.8))

                ax.set_title(f"{abbr}\n[{dose_unit}]", fontsize=10, weight='bold')
                ax.set_xlabel("Y (mg)", fontsize=8)
                ax.set_ylabel("削減額 (円)", fontsize=8)
                ax.grid(alpha=0.25)
                ax.legend(fontsize=6, loc='best')

            for j in range(i + 1, len(axes)):
                axes[j].axis('off')

            plt.tight_layout()
            plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
            print(f"✓ {OUT_PNG}")
            plt.show()

print("\n" + "="*80)
print("✓ 分析完了")
print("="*80)
print(f"\n出力ファイル:")
print(f"  - {OUT_DIR}/")
print(f"  - {FIG_DIR}/")
